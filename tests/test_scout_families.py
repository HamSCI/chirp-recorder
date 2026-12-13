import numpy as np
import pytest
from hamsci_dsp.chirp.fold import Family, FoldPeak, fold_dwell

from chirp_recorder.core.catalogue import load_seed
from chirp_recorder.scout.families import band_phase, seed_band, seed_families

U0 = 1796650000.0          # absolute UTC seconds, a whole second
BIN_HZ = 150.0


def test_seed_families_count():
    codar = [t for t in load_seed().values() if t.kind == "codar"]
    pairs = {(round(t.rate_hz_per_s, 1), round(t.period_s, 4)) for t in codar}
    assert len(pairs) == 26
    fams = seed_families()
    assert len(fams) == 18
    assert {f.period_s for f in fams} <= {0.25, 0.5, 1.0}


def _peak(fam, freq_hz):
    return FoldPeak(fam, 0, freq_hz, 30.0, 5.0, {0.25: 1.0, 0.5: 2.0, 1.0: 30.0}, BIN_HZ)


def test_seed_band_outside_every_band_names_none():
    f = next(f for f in seed_families() if f.key == "-25734@1")
    band = seed_band(_peak(f, 9.0e6))
    assert band.candidates == () and not band.ambiguous
    assert band.centre_hz is None and band.sweep_lo_hz is None
    assert band_phase(_peak(f, 9.0e6), band) == (None, BIN_HZ / abs(f.rate_hz_s))


def fold_tx(tx, phi, seed=3, n_bins=4000, frames=75):
    """Fold a synthetic dwell holding one sweep of seed transmitter ``tx``
    that starts ``phi`` s after each whole period of UTC.  Frames every
    0.15 s (±20 ms) on absolute UTC; the sweep lights one bin per frame,
    8 dB over N(0, 1) dB noise."""
    rng = np.random.default_rng(seed)
    f0 = tx.centre_hz - n_bins * BIN_HZ / 2
    u = U0 + 0.15 * np.arange(frames) + rng.uniform(-0.02, 0.02, frames)
    p = rng.normal(0.0, 1.0, (frames, n_bins)).astype(np.float32)
    start = tx.centre_hz + (tx.sweep_bw_hz / 2 if tx.rate_hz_per_s < 0
                            else -tx.sweep_bw_hz / 2)
    f = start + tx.rate_hz_per_s * np.mod(u - phi, tx.period_s)
    p[np.arange(frames), np.rint((f - f0) / BIN_HZ).astype(int)] += 8.0
    return fold_dwell(p, u, f0_hz=f0, bin_hz=BIN_HZ, families=seed_families())


def _circ(a, b, period):
    d = np.mod(a - b, period)
    return min(d, period - d)


@pytest.mark.parametrize("phi", [0.01, 0.1, 0.7])
def test_an_isolated_transmitter_gives_its_phase_and_centre(phi):
    # SDSL (4.647 MHz, -25734 Hz/s at 1 s) shares no band with its family.
    # Its fold peak sits |r|·phi above the band top, or for phi past P/2 in
    # the band: either way the seed names SDSL and the phase recovers phi.
    sdsl = load_seed()["SDSL"]
    (pk,) = fold_tx(sdsl, phi)
    band = seed_band(pk)
    assert not band.ambiguous and band.candidates == (sdsl.centre_hz,)
    assert band.centre_hz == sdsl.centre_hz
    assert band.sweep_lo_hz == sdsl.centre_hz - sdsl.sweep_bw_hz / 2
    phase, sigma = band_phase(pk, band)
    assert sigma == pytest.approx(BIN_HZ / 25733.9, rel=1e-6)
    assert _circ(phase, np.mod(-phi, 1.0), 1.0) <= sigma, (phi, phase)


@pytest.mark.parametrize("phi", [0.0, 0.1])
def test_overlapping_bands_give_no_phase(phi):
    # AGL1 (4.4505 MHz) and AMAG (4.463 MHz) sweep the same family over
    # overlapping bands: the peak qualifies for both, whose phases differ by
    # their centres' gap over |r| (0.49 s).  No phase, and no centre.
    agl1 = load_seed()["AGL1"]
    (pk,) = fold_tx(agl1, phi)
    band = seed_band(pk)
    assert band.ambiguous
    assert {4450500.0, 4463000.0} <= set(band.candidates)
    assert band.centre_hz is None and band.sweep_lo_hz is None
    assert band_phase(pk, band)[0] is None

