"""Sweep families from the HFRNet seed, for the scout's fold.

seed_families feeds the distinct (rate, period, sweep bandwidth) triples to
hamsci_dsp's families_from_seed.  seed_band names the seed bands of a fold
peak's family that could hold it, and band_phase turns the one band into an
arrival phase.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
from hamsci_dsp.chirp.fold import Family, FoldPeak, arrival_phase, families_from_seed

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


@dataclass(frozen=True)
class SeedBand:
    """The seed bands a fold peak could belong to.

    ``candidates`` holds the centre of each distinct qualifying band.
    ``sweep_lo_hz`` and ``sweep_bw_hz`` name the band to take the phase from,
    None when no band qualifies or when the candidates disagree on the phase
    (``ambiguous``).  ``centre_hz`` is set only when the qualifying bands
    share one centre: the transmitter's centre for the sweep row."""
    candidates: tuple[float, ...] = ()
    ambiguous: bool = False
    sweep_lo_hz: Optional[float] = None
    sweep_bw_hz: Optional[float] = None
    centre_hz: Optional[float] = None


def _phase(freq_hz: float, start_hz: float, rate: float, period: float) -> float:
    return float(np.mod((freq_hz - start_hz) / rate, period))


def seed_band(peak: FoldPeak, seed_path: Path | None = None) -> SeedBand:
    """The seed bands of ``peak``'s family (same period and sign, rate within
    10 %) that could hold the peak.

    The fold reports where the transmitter stands at each whole period of
    UTC.  A sweep that starts phi into the period puts that frequency |r|·phi
    beyond its start edge, or, when the fold kept the other half of the split
    sweep, inside its band.  So a band qualifies when the peak lies in it or
    within one sweep width beyond its start edge (above the top for a falling
    sweep, below the bottom for a rising one).  Two qualifying bands whose
    phases differ by more than phase_sigma_s (bin / |r|) leave the phase
    ambiguous: the nearest centre is no better a guess than the others."""
    fam = peak.family
    rate, period, f = fam.rate_hz_s, fam.period_s, float(peak.freq_hz)
    sigma = peak.bin_hz / abs(rate)
    bands: dict[tuple[float, float], float] = {}
    for t in _codar(seed_path):
        if abs(t.period_s - period) > _PERIOD_TOL:
            continue
        if (t.rate_hz_per_s > 0) != (rate > 0):
            continue
        if abs(t.rate_hz_per_s - rate) > _JOIN * abs(rate):
            continue
        bw = t.sweep_bw_hz
        lo, hi = t.centre_hz - bw / 2, t.centre_hz + bw / 2
        if not ((lo <= f <= hi + bw) if rate < 0 else (lo - bw <= f <= hi)):
            continue
        bands[(t.centre_hz, bw)] = _phase(f, hi if rate < 0 else lo, rate, period)
    if not bands:
        return SeedBand()
    keys = sorted(bands)
    phases = [bands[k] for k in keys]
    ambiguous = any(min(abs(a - b), period - abs(a - b)) > sigma
                    for a in phases for b in phases)
    centres = tuple(sorted({c for c, _ in keys}))
    if ambiguous:
        return SeedBand(candidates=centres, ambiguous=True)
    c, bw = keys[0]
    return SeedBand(candidates=centres, sweep_lo_hz=c - bw / 2, sweep_bw_hz=bw,
                    centre_hz=centres[0] if len(centres) == 1 else None)


def band_phase(peak: FoldPeak, band: SeedBand) -> tuple[Optional[float], float]:
    """arrival_phase over the band's own width (the family carries its
    widest member's): (phase_s or None, sigma_s)."""
    if band.sweep_lo_hz is None:
        return arrival_phase(peak, None)
    own = replace(peak, family=replace(peak.family, sweep_bw_hz=band.sweep_bw_hz))
    return arrival_phase(own, band.sweep_lo_hz)
