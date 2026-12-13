"""Sweep families from the HFRNet seed, for the scout's fold.

seed_families feeds the distinct (rate, period, sweep bandwidth) triples to
hamsci_dsp's families_from_seed.  seed_band names the lower sweep edge of the
seed transmitter that holds a given frequency.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from hamsci_dsp.chirp.fold import Family, families_from_seed

from chirp_recorder.core.catalogue import load_seed

_JOIN = 0.10          # families join within 10 % of rate
_PERIOD_TOL = 1e-3


@lru_cache(maxsize=8)
def _codar(seed_path):
    """The seed's CODAR transmitters with a rate, read once per path: the
    runner asks seed_band for every confirmed fold row."""
    return tuple(t for t in load_seed(seed_path).values()
                 if t.kind == "codar" and t.rate_hz_per_s)


def seed_families(seed_path: Path | None = None) -> list[Family]:
    """One Family per 10 % of rate at each period and sign, from the seed."""
    pairs: dict[tuple[float, float], float] = {}
    for t in _codar(seed_path):
        k = (round(t.rate_hz_per_s, 1), round(t.period_s, 4))
        pairs[k] = max(pairs.get(k, 0.0), t.sweep_bw_hz)
    return families_from_seed([(r, p, bw) for (r, p), bw in pairs.items()])


def seed_band(family: Family, freq_hz: float,
              seed_path: Path | None = None) -> float | None:
    """Lower sweep edge of the seed transmitter in `family` whose band holds
    freq_hz; the nearest centre wins when several do.  None when none does."""
    best = None
    for t in _codar(seed_path):
        if abs(t.period_s - family.period_s) > _PERIOD_TOL:
            continue
        if (t.rate_hz_per_s > 0) != (family.rate_hz_s > 0):
            continue
        if abs(t.rate_hz_per_s - family.rate_hz_s) > _JOIN * abs(family.rate_hz_s):
            continue
        half = t.sweep_bw_hz / 2
        if not (t.centre_hz - half <= freq_hz <= t.centre_hz + half):
            continue
        d = abs(t.centre_hz - freq_hz)
        if best is None or d < best[0]:
            best = (d, t.centre_hz - half)
    return None if best is None else best[1]
