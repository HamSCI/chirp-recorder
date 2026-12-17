"""Channels and groups: what one radiod channel can hold.

A channel holds the transmitters whose sweeps fit inside USABLE_FRACTION of
its sample rate.  Transmitters that share a waveform (TDMA sites) form one
group.  channel_errors refuses any transmitter its channel cannot receive.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from hamsci_dsp.chirp.waveform import Waveform, samples_per_period

from chirp_recorder.core.catalogue import Transmitter

SAMPLE_RATES_HZ = (64_000, 96_000, 128_000, 192_000)
USABLE_FRACTION = 0.8


@dataclass(frozen=True)
class Group:
    waveform: Waveform
    tx_ids: tuple[str, ...]


# Output rates for a channel radiod dechirps, slowest first.
DECHIRP_RATES_HZ = (8_000, 12_000, 16_000, 24_000, 32_000, 48_000, 64_000)
DECHIRP_USABLE = 0.47        # of the output rate, either side of zero
DECHIRP_MARGIN_HZ = 300.0    # room for radiod's filter skirt
RADIOD_BLOCK_S = 0.020       # the source refuses a radiod with longer blocks


@dataclass(frozen=True)
class Dechirp:
    """How radiod removes one group's sweep (docs/DECHIRP.md).

    radiod's oscillator starts its sweep `reference_s` after the period's
    start on UTC, so an echo of delay tau leaves as a steady tone at
    -rate * (tau - reference_s).  low_hz..high_hz passes the delays of
    `window_s` (seconds, low and high) and nothing else is heard.
    """
    window_s: tuple[float, float]
    sample_rate_hz: int
    start_hz: float           # the sweep's start frequency: radiod's `freq`
    low_hz: float
    high_hz: float

    @property
    def reference_s(self) -> float:
        return (self.window_s[0] + self.window_s[1]) / 2


@dataclass(frozen=True)
class SweepGrid:
    """Where radiod's sweeps fall in an interval, in output samples from its
    first sample: `onset`, any sweep's start (fractional), and `block0`, any
    radiod block's first sample, with `olen` samples a block."""
    onset: float
    block0: int
    olen: int


def dechirp_for(wf: Waveform, window_s: tuple[float, float]) -> Dechirp:
    """The channel that hears `window_s` of the waveform's delays, or ValueError."""
    lo, hi = (float(w) for w in window_s)
    if not (lo < hi and hi - lo < wf.period_s and -wf.period_s < lo and hi <= wf.period_s):
        raise ValueError(f"delay window {lo * 1e3:g} to {hi * 1e3:g} ms must run upward and "
                         f"hold less than one period ({wf.period_s:g} s)")
    if wf.sweep_s is not None and wf.sweep_s != wf.period_s:
        raise ValueError("a sweep shorter than its period breaks radiod's phase from sweep to sweep")
    turns = wf.centre_hz * wf.period_s      # radiod's oscillator turns this often per sweep
    if abs(turns - round(turns)) > 1e-6:
        raise ValueError(f"centre x period = {turns!r} is not a whole number: radiod's sweeps "
                         "would not start in phase, and Doppler would read wrong")
    half = abs(wf.rate_hz_per_s) * (hi - lo) / 2
    # radiod filters before it removes the sweep's run within one block
    low = -half - abs(wf.rate_hz_per_s) * RADIOD_BLOCK_S - DECHIRP_MARGIN_HZ
    high = half + DECHIRP_MARGIN_HZ
    need = max(-low, high)
    rate = next((r for r in DECHIRP_RATES_HZ if need <= DECHIRP_USABLE * r), None)
    if rate is None:
        raise ValueError(f"the window needs {2 * need:.0f} Hz, more than the top dechirped rate "
                         f"({DECHIRP_RATES_HZ[-1]} Hz) holds; narrow it, or record raw IQ")
    if wf.rate_hz_per_s > 0:
        low, high = -high, -low
    return Dechirp((lo, hi), rate, wf.centre_hz - wf.rate_hz_per_s * wf.period_s / 2, low, high)


@dataclass(frozen=True)
class ChannelPlan:
    name: str
    status: str
    centre_hz: float
    sample_rate_hz: int       # what radiod sends: the dechirped rate with `dechirp`
    groups: tuple[Group, ...]
    dechirp: Optional[Dechirp] = None


def dechirped_plan(name: str, status: str, centre_hz: float, groups: tuple[Group, ...],
                   window_s: tuple[float, float], interval_s: float) -> ChannelPlan:
    """A plan for a channel radiod dechirps, or ValueError."""
    if len(groups) != 1:
        raise ValueError("radiod removes one sweep per channel: a dechirped channel holds one "
                         f"group of transmitters, not {len(groups)}")
    wf = groups[0].waveform
    if centre_hz != wf.centre_hz:
        raise ValueError(f"centre_hz must be the group's own centre, {wf.centre_hz:.10g} Hz")
    sweeps = interval_s / wf.period_s
    if abs(sweeps - round(sweeps)) > 1e-9:
        raise ValueError(f"interval_s = {interval_s:g} must hold whole sweeps of {wf.period_s:g} s")
    d = dechirp_for(wf, window_s)
    return ChannelPlan(name, status, centre_hz, d.sample_rate_hz, groups, dechirp=d)


def groups_for(txs: list[Transmitter]) -> tuple[Group, ...]:
    """One group per waveform group key, in first-seen order."""
    by_key: dict[str, tuple[Waveform, list[str]]] = {}
    for t in txs:
        wf = t.waveform()
        by_key.setdefault(wf.group_key(), (wf, []))[1].append(t.id)
    return tuple(Group(wf, tuple(ids)) for wf, ids in by_key.values())


def _edges(t: Transmitter) -> tuple[float, float]:
    return t.centre_hz - t.sweep_bw_hz / 2, t.centre_hz + t.sweep_bw_hz / 2


def form_channels(txs: list[Transmitter], status: str, *,
                  max_rate_hz: int = 192_000) -> list[ChannelPlan]:
    rates = [r for r in SAMPLE_RATES_HZ if r <= max_rate_hz] or [max_rate_hz]
    limit = USABLE_FRACTION * max(rates)
    pending = sorted(txs, key=lambda t: (t.centre_hz, t.id))
    out: list[ChannelPlan] = []
    while pending:
        members = [pending.pop(0)]
        lo, hi = _edges(members[0])
        while pending:
            plo, phi = _edges(pending[0])
            if max(hi, phi) - min(lo, plo) > limit:
                break
            lo, hi = min(lo, plo), max(hi, phi)
            members.append(pending.pop(0))
        span = hi - lo
        rate = next((r for r in rates if USABLE_FRACTION * r >= span), max(rates))
        centre = (lo + hi) / 2
        out.append(ChannelPlan(f"{centre / 1e6:.4f}MHz", status, centre, rate,
                               groups_for(members)))
    return out


def channel_errors(ch: ChannelPlan, txs: dict[str, Transmitter]) -> list[str]:
    errs: list[str] = []
    if ch.status.strip().startswith("<"):
        errs.append(f"channel {ch.name}: status {ch.status!r} is a placeholder")
    if ch.dechirp is not None:          # dechirped_plan made every other check
        return errs + [f"channel {ch.name}: transmitter {t} is not in the catalogue"
                       for g in ch.groups for t in g.tx_ids if t not in txs]
    half_usable = USABLE_FRACTION * ch.sample_rate_hz / 2
    for g in ch.groups:
        for tid in g.tx_ids:
            t = txs.get(tid)
            if t is None:
                errs.append(f"channel {ch.name}: transmitter {tid} is not in the catalogue")
                continue
            lo, hi = _edges(t)
            if lo < ch.centre_hz - half_usable or hi > ch.centre_hz + half_usable:
                errs.append(
                    f"channel {ch.name}: transmitter {tid} sweeps "
                    f"{lo / 1e6:.4f}-{hi / 1e6:.4f} MHz, outside the usable band "
                    f"of {ch.sample_rate_hz} Hz around {ch.centre_hz / 1e6:.4f} MHz")
        try:
            samples_per_period(g.waveform, ch.sample_rate_hz)
        except ValueError:
            errs.append(
                f"channel {ch.name}: group {g.waveform.group_key()} period "
                f"{g.waveform.period_s} s holds no whole number of samples at "
                f"{ch.sample_rate_hz} Hz")
    return errs
