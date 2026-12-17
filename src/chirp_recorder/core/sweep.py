"""Tending radiod's sweep on a dechirped channel: command it, watch it, place it.

radiod times a sweep on its A/D sample count (docs/DECHIRP.md).  SweepTender
turns UTC into the SWEEP_START command, and reads back from every status poll
where the sweep really fell.  The read-back, not the command, places each
interval's echoes: a start that is a few milliseconds off moves the delay
window by that much and moves no delay.

A SPELL is a stretch of one radiod run over which every poll showed the same
sweep.  An interval counts only when one spell covers it from its first sample
to past its last.  radiod keeps no run-time channel across its own restart, so
each new run gets its own command.

Pure state: no clock reads, no I/O.  The caller sends the command.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Optional

from hamsci_dsp.chirp.waveform import Waveform
from hamsci_dsp.counter_map import CounterMap
from hamsci_dsp.t6_anchor import T6Anchor
from ka9q.slot_clock import rtp_diff

from chirp_recorder.core.channels import Dechirp

log = logging.getLogger(__name__)

MOVE_TOL_S = 0.002       # a start this far from where T6 puts it is commanded again
EPOCH_TOL_SAMPLES = 0.5  # input samples; a sweep further than this off its spell is another one
POLLS_PER_TRY = 3        # polls to wait for a command to show before sending it again
MAX_TRIES = 5
MAX_BAD_PAIRS = 3


class SweepRefused(RuntimeError):
    """radiod will not, or cannot be trusted to, run this sweep."""


@dataclass
class Spell:
    id: int
    run: int                 # the source's radiod-run number
    onset_index: float       # a sweep's start, as a CounterMap input index
    start: int               # RTP from which it holds
    confirmed: int           # RTP of the latest poll that showed it
    open: bool = True


class SweepTender:
    def __init__(self, dechirp: Dechirp, wf: Waveform, name: str,
                 anchor_reader: Callable[[], Optional[T6Anchor]], gps_to_utc_s: int,
                 same_run_tol_s: float):
        self.d, self.wf, self.name = dechirp, wf, name
        self._anchor = anchor_reader
        self._gps_to_utc_s = gps_to_utc_s
        self._same_run_tol_s = same_run_tol_s
        self.spells: list[Spell] = []
        self._run: Optional[int] = None
        self._start: Optional[float] = None     # the start commanded in this run
        self._basis = ""
        self._tries = self._waited = self._bad_pairs = 0
        self.commands = 0

    def _wanted(self, m: CounterMap, adc_offset: float) -> tuple[float, str]:
        """(sweep start, its basis): T6's anchor, else radiod's own GPS time."""
        P = self.wf.period_s
        a = self._anchor()
        if a is not None and a.same_run(m.input_epoch_gps_s, self._same_run_tol_s):
            return (a.sweep_start_s(P, adc_offset) - self.d.reference_s) % P, "t6"
        at_zero = m.input_epoch_gps_s + self._gps_to_utc_s - adc_offset / m.input_samprate
        return (at_zero - self.d.reference_s) % P, "radiod"

    def _shows(self, reply, start: float) -> bool:
        def near(v, want, tol):
            return v is not None and abs(v - want) <= tol
        P = self.wf.period_s
        got = getattr(reply, "sweep_start", None)
        return (near(getattr(reply, "sweep_rate", None), self.wf.rate_hz_per_s, 1e-3)
                and near(getattr(reply, "sweep_period", None), P, 1e-9)
                and got is not None and abs((got - start + P / 2) % P - P / 2) < 1e-9
                and getattr(reply, "sweep_epoch_sample", None) is not None)

    def poll(self, reply, p, m: CounterMap, run: int) -> Optional[float]:
        """Take one status reply that agrees with the run's map.  Returns the
        SWEEP_START to command now, or None."""
        fir = getattr(reply, "filter_fir_length", None)
        a_rtp = getattr(reply, "anchor_rtp", None)
        a_in = getattr(reply, "anchor_input_sample", None)
        if not fir or a_rtp is None or a_in is None:
            return None
        if not m.pairs_status_one_block_early(int(a_rtp), int(a_in)):
            self._bad_pairs += 1
            if self._bad_pairs >= MAX_BAD_PAIRS:
                raise SweepRefused(f"radiod pairs its counters otherwise than {self.name} assumes "
                                   "(CounterMap.adc_offset); no sweep can be timed from it")
            return None
        self._bad_pairs = 0
        if run != self._run:
            self._close()
            self._run, self._start, self._basis = run, None, ""
            self._tries = self._waited = 0
        off = m.adc_offset(int(fir))
        P = self.wf.period_s
        want, basis = self._wanted(m, off)
        if self._start is not None:
            gap = abs((want - self._start + P / 2) % P - P / 2)
            if gap > MOVE_TOL_S and (basis == "t6" or self._basis != "t6"):
                log.warning("channel %s: the sweep sits %.1f ms from where %s puts it; moving it",
                            self.name, gap * 1e3, basis)
                return self._send(want, basis)
            if self._shows(reply, self._start):
                self._tries = self._waited = 0
                self._extend(reply, p, m, run, off)
                return None
            if self._open() is not None:
                log.error("channel %s: radiod no longer runs the commanded sweep; commanding "
                          "it again", self.name)
                return self._send(self._start, self._basis)
            self._waited += 1
            if self._waited < POLLS_PER_TRY:
                return None
            return self._send(self._start, self._basis)
        return self._send(want, basis)

    def _send(self, start: float, basis: str) -> float:
        self._close()
        if self._tries >= MAX_TRIES:
            raise SweepRefused(f"radiod did not take the sweep of {self.name} after "
                               f"{self._tries} commands (its log says why)")
        self._tries += 1
        self._waited = 0
        self._start, self._basis = start, basis
        self.commands += 1
        log.info("channel %s: sweep %.3f Hz/s every %g s, start %.9f s (from %s)", self.name,
                 self.wf.rate_hz_per_s, self.wf.period_s, start, basis)
        return start

    def _open(self) -> Optional[Spell]:
        return self.spells[-1] if self.spells and self.spells[-1].open else None

    def _close(self) -> None:
        s = self._open()
        if s is not None:
            s.open = False

    def _extend(self, reply, p, m: CounterMap, run: int, off: float) -> None:
        e = int(reply.sweep_epoch_sample) - off + float(getattr(reply, "sweep_epoch_frac", 0) or 0)
        s = self._open()
        if s is not None:
            per = self.wf.period_s * m.input_samprate
            d = (e - s.onset_index + per / 2) % per - per / 2
            if abs(d) <= EPOCH_TOL_SAMPLES:
                s.confirmed = p.rtp_timesnap
                s.onset_index = e          # fresh, so later differences stay small
                return
            self._close()
        self.spells.append(Spell(len(self.spells) and self.spells[-1].id + 1, run, e,
                                 p.rtp_timesnap, p.rtp_timesnap))
        del self.spells[:-8]

    def current(self) -> Optional[Spell]:
        return self._open()

    def verdict(self, run: int, first: int, end: int):
        """("ok", spell), ("drop", None) or ("wait", None) for samples [first, end)."""
        mine = [s for s in self.spells if s.run == run]
        for s in reversed(mine):
            if rtp_diff(first, s.start) < 0:
                continue
            if rtp_diff(s.confirmed, end) >= 0:
                return "ok", s
            return ("wait", None) if s.open else ("drop", None)
        return ("drop", None) if mine or self._run not in (None, run) else ("wait", None)
