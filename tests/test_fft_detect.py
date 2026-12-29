"""detect_group on FFTW (single precision) against the numpy path (double).

Same arrivals, delays within a few ns, levels and Dopplers to tight
tolerances; one forward FFT of the sweeps per interval; and the one place
where single precision would visibly hurt (the channel mixer) stays double.
"""
import time

import numpy as np
import pytest
from hamsci_dsp.chirp.screen import half_band_db, null_levels
from hamsci_dsp.chirp.clean import matched_profile
from hamsci_dsp.chirp.waveform import Waveform, samples_per_period

from chirp_recorder.core import detect as D
from chirp_recorder.core import fft as F
from chirp_recorder.core.channels import Group

WF = Waveform(4.463e6, -25_733.913, 1.0, None, 1945.6e-6, 0.5)
G = Group(WF, ("A",))
WF13 = Waveform(13.4499e6, -99_260.0, 0.5, None, 972.8e-6, 0.5)
G13 = Group(WF13, ("B",))

needs_fftw = pytest.mark.skipif(not F.fftw_available(), reason="libfftw3f.so.3 not loadable")

CASES = {
    # (fs, channel centre, group, synth kwargs)
    "three_paths_doppler": (64_000, 4.463e6, G, dict(
        arrivals=[(0.004120, 1.0, 0.2), (0.042906, 0.5, -0.12), (0.0031, 0.3, 0.05)])),
    "weak": (64_000, 4.463e6, G, dict(arrivals=[(0.0429, 0.1)], doppler_hz=0.2, seed=3)),
    "noise_only": (64_000, 4.463e6, G, dict(arrivals=[], seed=5)),
    "off_centre_128k": (128_000, 13.4750e6, G13, dict(
        arrivals=[(0.1, 1.0), (0.2031, 0.4)], centre_offset_hz=-25_100, doppler_hz=0.3,
        wf=WF13, seed=11)),
}


def _run(x, fs, centre, group, name):
    with F.using(name):
        return D.detect_group(x, fs=fs, channel_centre_hz=centre, group=group)


@needs_fftw
@pytest.mark.parametrize("case", sorted(CASES))
def test_fftw_matches_numpy(synth, case):
    fs, centre, group, kw = CASES[case]
    x = synth(fs=fs, seconds=30, **kw)
    a, b = _run(x, fs, centre, group, "numpy"), _run(x, fs, centre, group, "fftw")
    assert b.n_sweeps == a.n_sweeps and b.rejected == a.rejected
    assert abs(b.null_max_db - a.null_max_db) < 1e-3
    assert abs(b.null_median_db - a.null_median_db) < 1e-3
    assert len(b.arrivals) == len(a.arrivals)
    assert (len(a.arrivals) == 0) == (not kw["arrivals"])
    for p, q in zip(a.arrivals, b.arrivals):
        assert abs(q.tau_ns - p.tau_ns) <= 4
        assert abs(q.tau_zero_doppler_ns - p.tau_zero_doppler_ns) <= 4
        assert q.tau_uncorrected_ns == p.tau_uncorrected_ns
        assert abs(q.level_db - p.level_db) < 1e-3
        assert abs(q.half_band_db - p.half_band_db) < 1e-3
        assert abs(q.delay_sigma_ns - p.delay_sigma_ns) < 1e-3 * p.delay_sigma_ns
        assert (q.doppler_hz is None) == (p.doppler_hz is None)
        if p.doppler_hz is not None:
            assert abs(q.doppler_hz - p.doppler_hz) < 1e-4
        assert abs(q.doppler_coherence - p.doppler_coherence) < 1e-4
        assert (q.clean_tag, q.overlap_flag, q.doppler_clipped, q.doppler_low_coherence) == \
            (p.clean_tag, p.overlap_flag, p.doppler_clipped, p.doppler_low_coherence)
        assert np.allclose(q.slow, p.slow, rtol=0, atol=1e-5 * np.abs(p.slow).max())


@pytest.mark.parametrize("name", ["numpy", pytest.param("fftw", marks=needs_fftw)])
def test_sweeps_are_transformed_once_per_interval(synth, name):
    fs = 64_000
    x = synth(fs=fs, seconds=12, arrivals=[(0.004120, 1.0), (0.042906, 0.5)], doppler_hz=0.2)
    n = samples_per_period(WF, fs)
    F.counts().clear()
    _run(x, fs, 4.463e6, G, name)
    c = F.counts()
    assert c[("fft", (12, n), 1)] == 1          # fft(sweeps): hoisted
    # inverse: the plain matched filter, 12 null rates, 2 half-bands per arrival screened
    assert c[("ifft", (12, n), 1)] >= 1 + 12 + 2


def test_spectrum_helpers_match_hamsci_dsp(synth):
    """The hoisted helpers reproduce hamsci-dsp's matched_profile, null_levels
    and half_band_db exactly on the numpy path, so they cannot drift apart."""
    fs = 64_000
    x = synth(fs=fs, seconds=6, arrivals=[(0.0429, 1.0)]).astype(np.complex128)
    sweeps = x.reshape(6, -1)
    with F.using("numpy"):
        X = F.fft(sweeps, axis=1)
        R = D._mf_output(X, WF, fs)
        assert np.allclose(D._power(R), matched_profile(sweeps, WF, fs), rtol=1e-12)
        assert np.allclose(D._null_levels(X, WF, fs), null_levels(sweeps, WF, fs), rtol=1e-12)
        for tau in (0.0429, 0.3):
            assert abs(D._half_band_db(X, WF, fs, tau) - half_band_db(sweeps, WF, fs, tau)) < 1e-9


def test_mixer_keeps_its_phase():
    """A plain complex64 mixer on a 30 s 192 kS/s interval, 25 kHz off centre,
    carries ~0.4 rad of phase error by its end (float32 holds 2*pi*f*n/fs to
    24 bits only), which would smear the slow-time phase and the Doppler fit.
    rotate_rows also works in complex64, and must not."""
    fs, shift, m = 192_000, 25_100.3, 30
    k = np.arange(m * fs)
    ref = np.exp(-2j * np.pi * shift * k / fs)
    single = np.exp((-2j * np.pi * shift * k.astype(np.float32) / np.float32(fs)).astype(np.complex64))
    err = np.abs(np.angle(single * np.conj(ref)))
    assert err[-fs:].max() > 0.05          # single precision would hurt here
    ones = np.ones((m, fs), np.complex64)
    got = D.rotate_rows(ones, shift, fs)
    assert got.dtype == np.complex64
    assert np.abs(got.reshape(-1) - ref).max() < 1e-6
    # an interval taken in blocks is the interval taken whole
    assert np.array_equal(D.rotate_rows(ones[12:], shift, fs, first=12), got[12:])


@needs_fftw
def test_speed_report(synth, capsys):
    """Prints CPU seconds of detect_group per backend.  Never fails on timing."""
    fs = 128_000
    x = synth(fs=fs, seconds=30, arrivals=[(0.004120, 1.0), (0.042906, 0.5)], doppler_hz=0.2)
    out = {}
    for name in ("numpy", "fftw"):
        _run(x[: 2 * fs], fs, 4.463e6, G, name)          # warm plans and caches
        t = time.process_time()
        _run(x, fs, 4.463e6, G, name)
        out[name] = time.process_time() - t
    with capsys.disabled():
        print(f"\n[speed] detect_group 30 s @128 kS/s CPU-s: numpy {out['numpy']:.2f}, "
              f"fftw {out['fftw']:.2f} ({out['numpy'] / max(out['fftw'], 1e-9):.1f}x)")


# --- physics/dechirp.py: the stopgap's range FFTs ---------------------------

def _cpi(fs=64_000, seconds=20, seed=4):
    from chirp_recorder.physics.dechirp import make_replica
    rng = np.random.default_rng(seed)
    n = fs                                          # 1 sweep per second
    rep = make_replica(n, fs, -25_733.913)
    m = seconds
    x = np.zeros(m * n, complex)
    for tau, amp, f in ((0.0041, 1.0, 0.2), (0.0429, 0.3, -0.1)):
        sh = np.roll(np.tile(rep, m), int(round(tau * fs)))
        x += amp * sh * np.exp(2j * np.pi * f * np.arange(m * n) / fs)
    x += 2 * (rng.standard_normal(x.size) + 1j * rng.standard_normal(x.size))
    return x.astype(np.complex64), fs


@pytest.mark.parametrize("name", ["numpy", pytest.param("fftw", marks=needs_fftw)])
def test_dechirp_routes_through_fft_module(name):
    from chirp_recorder.physics.dechirp import dechirp, range_profile
    x, fs = _cpi(seconds=4)
    F.counts().clear()
    with F.using(name):
        got = dechirp(x, sample_rate_hz=fs, sweep_rate_hz_per_s=-25_733.913, sweep_repetition_hz=1.0)
        range_profile(got)
        assert F.counts()[("fft", (4, fs), 1)] == 1
        assert F.counts()[("fft", (4, fs), 0)] == 0      # the profile needs no slow-time FFT
        rd = got.range_doppler
        assert F.counts()[("fft", (4, fs), 0)] == 1      # it runs when somebody asks
    energy = (np.abs(rd) ** 2).sum(axis=0)
    assert np.allclose(range_profile(got), energy, rtol=1e-4)


@needs_fftw
def test_dechirp_fftw_matches_numpy():
    from chirp_recorder.physics.dechirp import dechirp, range_profile
    x, fs = _cpi()
    kw = dict(sample_rate_hz=fs, sweep_rate_hz_per_s=-25_733.913, sweep_repetition_hz=1.0)
    with F.using("numpy"):
        a = dechirp(x, **kw)
    with F.using("fftw"):
        b = dechirp(x, **kw)
    assert b.range_spectrum.dtype == a.range_spectrum.dtype == np.complex64
    assert b.range_doppler.shape == a.range_doppler.shape
    assert b.n_sweeps_rejected == a.n_sweeps_rejected
    scale = np.abs(a.range_doppler).max()
    assert np.abs(b.range_doppler - a.range_doppler).max() < 1e-5 * scale
    pa, pb = range_profile(a), range_profile(b)
    assert np.argmax(pa) == np.argmax(pb)
    top = np.argsort(pa)[-50:]
    assert np.max(np.abs(10 * np.log10(pb[top] / pa[top]))) < 1e-3
