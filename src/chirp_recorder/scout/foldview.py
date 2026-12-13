"""The fine view's fold: pending nominations, the line search's duplicates,
and the 1 s and 0.5 s siblings of a 2 s or 3 s streak.

A fold peak becomes a sweep row only on its repeat.  ``Pending`` holds each
nomination by (family key, frequency).  The next fine dwell whose span covers
that frequency is its next visit: a peak of the same family key within
``tol_hz`` confirms it: the same period and sign, its family's rate within
``REPEAT_RATE_FRAC`` of the pending's, measured against the larger of the
two magnitudes (R14: at 0.15 s frames the fold cannot
tell -22058 from -25734 Hz/s, so the key may flip between visits).  Either way that dwell's own peaks then replace every
pending it covered, so a steady source confirms on every visit after its
first and an unconfirmed one drops at its next visit.  A pending no dwell
revisits drops after ``PENDING_MAX_AGE_S`` on the monotonic clock.

Pure apart from the clock value the caller passes in.
"""
from __future__ import annotations

import json
from typing import Iterator, Optional, Sequence

import numpy as np
from hamsci_dsp.chirp.fold import FoldPeak, cfar, fold
from hamsci_dsp.chirp.streaks import Streak

PENDING_MAX_AGE_S = 7200.0       # monotonic seconds
# The fold's rate resolution at 0.15 s frames: a frame smears a sweep over
# |r|·0.15 s, so rates closer than ~15 % at P = 1 s fold alike (R14).
REPEAT_RATE_FRAC = 0.15          # a repeat may come from a family this near in rate
MATCH_RATE_FRAC = 0.15           # a streak duplicates a fold peak this near in rate
LONG_PERIODS = (2.0, 3.0)        # line-search periods whose siblings fold
LONG_PERIOD_TOL = 0.02           # a measured period within 2 % of 2 or 3 s
SIBLING_PERIODS = (1.0, 0.5)     # longer first: each may take over from the one before
SIBLING_WIN = 0.85               # the shorter wins at this share of the longer's score
# A weaker peak of another family whose sweep band could overlap a stronger
# peak's, below this share of its sigma, is that sweep's shadow.  Measured:
# the 11-19 SIGMA recording's AGL1 (26-29 sigma at -25734@1) casts
# -25734@0.5 at 0.32-0.63 of it and -22058@0.5/0.25 at 0.37-0.52; a
# synthetic +20 dB AGL1 casts nine at 0.12-0.47.  All repeat visit to visit.
SHADOW_RATIO = 0.7


class Pending:
    """Nominations waiting for their repeat:
    {(family key, freq_hz): (seen_at, family rate, family period)}."""

    def __init__(self) -> None:
        self.items: dict[tuple[str, float], tuple[float, float, float]] = {}

    def __iter__(self) -> Iterator[tuple[str, float]]:
        return iter(list(self.items))

    def __len__(self) -> int:
        return len(self.items)

    def visit(self, peaks: Sequence[FoldPeak], *, lo_hz: float, hi_hz: float,
              tol_hz: float, now: float) -> list[bool]:
        """One dwell over [lo_hz, hi_hz): whether each peak confirms a pending
        one, after which this dwell's peaks replace the pendings it covered.

        A pending counts as covered only when it lies at least its family's
        sweep span |r|·P inside either edge: fold_dwell drops a peak that
        close to an edge, so this dwell could never repeat it there.

        One source gives one row.  Peaks claim pendings strongest first, each
        pending confirming at most one peak and each peak at most one pending.
        A confirmed peak also stands down when a stronger confirmed peak of a
        neighbouring family (same period and sign, rate within
        REPEAT_RATE_FRAC) lies within their combined sweep widths: -22058 and
        -25734 Hz/s fold alike and can both hold pendings for one sweep."""
        self.items = {k: v for k, v in self.items.items() if now - v[0] <= PENDING_MAX_AGE_S}

        def inside(k: tuple[str, float]) -> bool:
            _, rate, period = self.items[k]
            m = abs(rate) * period
            return lo_hz + m <= k[1] < hi_hz - m

        covered = [k for k in self.items if inside(k)]
        slack = 1e-6 * max(tol_hz, 1.0)

        def repeats(p: FoldPeak, k: tuple[str, float]) -> bool:
            _, rate, period = self.items[k]
            return (_neighbours(p.family.rate_hz_s, p.family.period_s, rate, period)
                    and abs(k[1] - p.freq_hz) <= tol_hz + slack)

        confirmed = [False] * len(peaks)
        free = list(covered)
        won: list[FoldPeak] = []
        for i in sorted(range(len(peaks)), key=lambda j: -peaks[j].sigma):
            p = peaks[i]
            k = next((k for k in free if repeats(p, k)), None)
            if k is None:
                continue
            free.remove(k)
            if any(_neighbours(p.family.rate_hz_s, p.family.period_s,
                               w.family.rate_hz_s, w.family.period_s)
                   and abs(p.freq_hz - w.freq_hz)
                   <= p.family.sweep_bw_hz + w.family.sweep_bw_hz for w in won):
                continue
            won.append(p)
            confirmed[i] = True
        for k in covered:
            del self.items[k]
        for p in peaks:
            self.items[(p.family.key, float(p.freq_hz))] = (
                now, p.family.rate_hz_s, p.family.period_s)
        return confirmed


def _neighbours(r1: float, p1: float, r2: float, p2: float) -> bool:
    """Same period and sign, rates within REPEAT_RATE_FRAC of the larger."""
    return (abs(p1 - p2) <= 1e-6 and r1 * r2 > 0
            and abs(r1 - r2) <= REPEAT_RATE_FRAC * max(abs(r1), abs(r2)))


def drop_shadows(peaks: Sequence[FoldPeak]) -> tuple[list[FoldPeak], int]:
    """Peaks less the shadows of stronger ones (strongest first), and how many
    went.  A peak is a shadow when a stronger peak of another family stands
    within the two families' sweep widths of it (their bands could overlap)
    and it scores below SHADOW_RATIO of that peak.  fold_dwell already drops
    same-rate period images and opposite-sign aliases; a strong sweep still
    stacks part-way at a neighbouring rate or period, every visit alike, so
    the repeat rule cannot catch it.  A real transmitter so shadowed loses
    only its fold row: the line search may still report it."""
    kept: list[FoldPeak] = []
    for c in sorted(peaks, key=lambda p: -p.sigma):
        if any(k.family.key != c.family.key
               and abs(c.freq_hz - k.freq_hz) <= k.family.sweep_bw_hz + c.family.sweep_bw_hz
               and c.sigma < SHADOW_RATIO * k.sigma for k in kept):
            continue
        kept.append(c)
    return kept, len(peaks) - len(kept)


def duplicates_fold(s: Streak, peaks: Sequence[FoldPeak], tol_hz: float,
                    frame_s: float = 0.0) -> bool:
    """Whether a line-search streak is a fold peak seen again: same sign, rate
    within MATCH_RATE_FRAC (15 %, of the larger magnitude) of the peak's family, and the peak's frequency within tol_hz
    of the streak's centre or anywhere on its swept band (the fold reports
    the frequency at each whole period, which may sit anywhere on the band,
    and up to one frame's sweep, |r|·frame_s, past it: each frame lights every
    bin the sweep crossed in it)."""
    lo = s.centre_hz - s.span_hz / 2 - tol_hz
    hi = s.centre_hz + s.span_hz / 2 + tol_hz
    for p in peaks:
        r = p.family.rate_hz_s
        big = max(abs(r), abs(s.rate_hz_per_s))
        if r * s.rate_hz_per_s <= 0 or abs(s.rate_hz_per_s - r) > MATCH_RATE_FRAC * big:
            continue
        smear = abs(r) * max(frame_s, 0.0)
        if abs(s.centre_hz - p.freq_hz) <= tol_hz or lo - smear <= p.freq_hz <= hi + smear:
            return True
    return False


def is_long_period(s: Streak) -> bool:
    return s.period_s is not None and any(
        abs(s.period_s - p) <= LONG_PERIOD_TOL * p for p in LONG_PERIODS)


def sibling_period(z: np.ndarray, u_s: np.ndarray, s: Streak, *, f0_hz: float,
                   bin_hz: float, tol_hz: float) -> tuple[float, dict]:
    """Fold whitened frames ``z`` at the streak's rate and its own period, then
    at 1 s and 0.5 s; each score is the best CFAR score over the streak's
    band (± tol_hz).  The shorter period wins when it reaches SIBLING_WIN of
    the longer.  Returns (period, {period: score})."""
    n = z.shape[1]
    a = int(np.floor((s.centre_hz - s.span_hz / 2 - tol_hz - f0_hz) / bin_hz))
    b = int(np.ceil((s.centre_hz + s.span_hz / 2 + tol_hz - f0_hz) / bin_hz)) + 1
    a, b = max(a, 0), min(b, n)
    own = float(s.period_s)

    def score(p: float) -> float:
        c = cfar(fold(z, u_s, s.rate_hz_per_s, p, bin_hz))
        return float(c[a:b].max()) if b > a else float("-inf")

    scores = {own: score(own)}
    best = own
    for p in SIBLING_PERIODS:
        scores[p] = score(p)
        if scores[p] >= SIBLING_WIN * scores[best]:
            best = p
    return best, scores


def peak_streak(peak: FoldPeak, centre_hz: Optional[float], n_sweeps: int) -> Streak:
    """A fold peak dressed as a streak for match_key and reject_match: centred
    on the seed transmitter the peak belongs to when the seed names one
    (``seed_band``'s centre_hz), else on the peak."""
    fam = peak.family
    centre = peak.freq_hz if centre_hz is None else centre_hz
    return Streak(centre_hz=float(centre), span_hz=float(fam.sweep_bw_hz),
                  rate_hz_per_s=float(fam.rate_hz_s), period_s=float(fam.period_s),
                  duration_s=None, snr_db=20.0 * float(np.log10(max(peak.sigma, 1e-12))),
                  n_sweeps=int(n_sweeps), fit_score=1.0, clipped=False, starts_s=())


def scores_json(scores: dict) -> str:
    return json.dumps({f"{p:g}": round(v, 2) for p, v in scores.items()})
