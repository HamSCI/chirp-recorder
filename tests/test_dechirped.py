"""The detector for a channel radiod has already dechirped (core/dechirped.py).

`scene` builds one radio-frequency scene at 128 kS/s about the group's centre.
The raw path reads it as it stands.  `radiod` turns it into what radiod sends
for a swept channel: mixed with the sweeping oscillator (which runs past the
period's end until the next 20 ms block), filtered to the channel's passband,
and cut to the output rate.  Both paths must then agree.
"""
import numpy as np
import pytest
from hamsci_dsp.chirp.waveform import Waveform

from chirp_recorder.core.channels import Dechirp, Group, SweepGrid, dechirp_for
from chirp_recorder.core.dechirped import detect_dechirped
from chirp_recorder.core.detect import detect_group

WF = Waveform(4_450_500.0, -25_733.913, 1.0, None, None, 0.5)
UP = Waveform(4_450_500.0, 25_733.913, 1.0, None, None, 0.5)
WIDE = Waveform(26_251_000.0, -400_710.0, 0.25, None, None, 0.5)
TG = 1945.6e-6
FS = 128_000
OLEN = 160            # 20 ms at 8 kS/s
BLOCK_S = 0.020


def scene(arrivals, *, seconds=30, t0=0.3271, wf=WF, noise=0.3, seed=1, doppler=0.0, fs=FS,
          gate_s=TG):
    """Echoes (delay_s, amplitude) of sweeps that start on the second, gated.
    Sample 0 falls `t0` after a second.  Phase is true RF phase less the centre's."""
    t = t0 + np.arange(int(fs * seconds)) / fs
    rng = np.random.default_rng(seed)
    x = noise * (rng.standard_normal(t.size) + 1j * rng.standard_normal(t.size))
    for tau, amp in arrivals:
        s = (t - tau) % wf.period_s
        on = (s / gate_s) % 1.0 < 0.5 if gate_s else 1.0
        x += amp * on * np.exp(1j * np.pi * wf.rate_hz_per_s * (s - wf.period_s / 2) ** 2
                               - 2j * np.pi * ((wf.centre_hz * tau) % 1.0)
                               + 2j * np.pi * doppler * t)
    return x


def radiod(x, plan, *, t0=0.3271, wf=WF, fs=FS, block0=37):
    """(samples, SweepGrid) as radiod sends the scene for this plan."""
    d = plan
    P = wf.period_s
    dec = fs // d.sample_rate_hz
    olen = round(BLOCK_S * d.sample_rate_hz)
    onset = ((d.reference_s - t0) % P) * d.sample_rate_hz       # output samples
    t = np.arange(x.size) / fs
    ts = (t - onset / d.sample_rate_hz) % P
    # the oscillator sees the period's end only at the next block's first sample
    j = np.arange(x.size) / dec
    blk = np.floor((j - block0) / olen) * olen + block0
    tb = (blk - onset) / d.sample_rate_hz % P
    lo_t = tb + (j - blk) / d.sample_rate_hz
    lo = np.pi * wf.rate_hz_per_s * (lo_t - P / 2) ** 2
    y = x * np.exp(-1j * lo)
    Y = np.fft.fft(y)
    f = np.fft.fftfreq(y.size, 1 / fs)
    Y[(f < d.low_hz) | (f > d.high_hz)] = 0
    del ts
    return np.fft.ifft(Y)[::dec].astype(np.complex64), SweepGrid(onset=onset, block0=block0, olen=olen)


def both(arrivals, *, wf=WF, window=(-0.030, 0.110), **kw):
    g = Group(wf, ("T",))
    d = dechirp_for(wf, window)
    x = scene(arrivals, wf=wf, **kw)
    y, grid = radiod(x, d, wf=wf)
    raw = detect_group(x, fs=FS, channel_centre_hz=wf.centre_hz, group=g)
    return raw, detect_dechirped(y, dechirp=d, group=g, grid=grid)


def by_delay(r):
    return sorted(r.arrivals, key=lambda a: a.tau_ns)


def test_the_4mhz_channel_fits_in_8_kilosamples():
    d = dechirp_for(WF, (-0.030, 0.110))
    assert isinstance(d, Dechirp)
    assert d.sample_rate_hz == 8_000
    assert d.reference_s == pytest.approx(0.040)
    assert d.start_hz == pytest.approx(4_450_500 + 25_733.913 / 2)
    # echoes at the window's ends beat at -+1801 Hz; the block's own sweep adds 515 Hz below
    assert d.low_hz < -1801 - 515 and d.high_hz > 1801
    assert max(-d.low_hz, d.high_hz) < 0.47 * 8_000


def test_an_up_sweep_mirrors_the_band():
    a, b = dechirp_for(WF, (-0.030, 0.110)), dechirp_for(UP, (-0.030, 0.110))
    assert b.low_hz == pytest.approx(-a.high_hz) and b.high_hz == pytest.approx(-a.low_hz)


@pytest.mark.parametrize("wf", [WF, UP])
def test_same_arrivals_as_the_raw_path(wf):
    raw, de = both([(0.0153, 1.0), (0.0629, 0.5), (0.0421, 0.25)], wf=wf)
    a, b = by_delay(raw), by_delay(de)
    assert len(a) == len(b) == 3
    for p, q in zip(a, b):
        assert abs(p.tau_ns - q.tau_ns) < 1_000
        assert abs(p.level_db - q.level_db) < 1.5
        assert q.clean_tag == "A" and q.half_band_db < 1.0
    assert de.n_sweeps == 29                    # 30 s from mid-sweep hold 29 whole sweeps
    assert de.gate.period_s == pytest.approx(TG, rel=0.01)


def test_strong_delays_hold_to_a_few_nanoseconds():
    _, de = both([(0.0153217, 1.0)], noise=0.01)
    want = round(((0.0153217 - 0.3271) % 1.0) * 1e9)     # from sample 0
    assert len(de.arrivals) == 1 and abs(de.arrivals[0].tau_ns - want) < 20


@pytest.mark.parametrize("tau", [-0.022, 0.0, 0.1035])
def test_the_whole_window_is_heard(tau):
    _, de = both([(tau, 1.0)])
    want = ((tau - 0.3271) % 1.0) * 1e9
    assert len(de.arrivals) == 1 and abs(de.arrivals[0].tau_ns - want) < 1_000


def test_noise_alone_gives_nothing():
    _, de = both([])
    assert de.arrivals == [] and de.null_max_db < 10


def test_doppler_is_measured_and_taken_out():
    raw, de = both([(0.0429, 1.0)], doppler=0.2, noise=0.05)
    a, b = raw.arrivals[0], de.arrivals[0]
    assert abs(b.doppler_hz - 0.2) < 0.005
    want = ((0.0429 - 0.3271) % 1.0) * 1e9
    assert abs(b.tau_ns - want) < 100              # 0.2 Hz would move it 7.8 us
    assert abs(b.tau_uncorrected_ns - want) > 5_000
    assert abs(a.doppler_hz - b.doppler_hz) < 0.005


def test_carrier_phase_turns_with_the_path_as_the_raw_path_does():
    """A longer path turns the carrier by centre * change; the fixed difference
    between the two paths' phases (the oscillators' own) does not depend on it."""
    diffs = []
    for tau in (0.0429, 0.0429 + 70e-9, 0.0581):
        raw, de = both([(tau, 1.0)], noise=0.02)
        diffs.append(de.arrivals[0].carrier_phase_rad - raw.arrivals[0].carrier_phase_rad)
    for d in diffs[1:]:
        assert abs((d - diffs[0] + np.pi) % (2 * np.pi) - np.pi) < 0.1


def test_the_fast_26_mhz_sweep_in_its_own_window():
    g = Group(WIDE, ("T",))
    d = dechirp_for(WIDE, (0.155, 0.195))
    assert d.sample_rate_hz == 48_000
    fs = 192_000
    x = scene([(0.1712, 1.0), (0.1836, 0.6)], wf=WIDE, fs=fs, gate_s=486.4e-6)
    y, grid = radiod(x, d, wf=WIDE, fs=fs)
    de = by_delay(detect_dechirped(y, dechirp=d, group=g, grid=grid))
    want = sorted(((tau - 0.3271) % 0.25) * 1e9 for tau in (0.1712, 0.1836))
    assert len(de) == 2
    assert all(abs(a.tau_ns - w) < 200 for a, w in zip(de, want))


def test_an_echo_outside_the_window_never_folds_into_it():
    """Ungated: a gated one reaches in with its ladder's outer rungs, and the
    detector cannot tell them from echoes (docs/DECHIRP.md, limits)."""
    _, de = both([(0.500, 3.0), (0.150, 3.0)], gate_s=None)
    assert de.arrivals == []


def test_less_than_one_sweep_gives_an_empty_result():
    d = dechirp_for(WF, (-0.030, 0.110))
    r = detect_dechirped(np.zeros(9_000, np.complex64), dechirp=d, group=Group(WF, ("T",)),
                         grid=SweepGrid(onset=4_000.0, block0=0, olen=OLEN))
    assert r.n_sweeps == 0 and r.arrivals == []


@pytest.mark.parametrize("wf,window,why", [
    (WF, (0.110, -0.030), "window"),
    (WF, (-0.6, 0.5), "window"),
    (Waveform(4_450_500.3, -25_733.913, 1.0, None, None, 0.5), (-0.030, 0.110), "whole"),
    (Waveform(4_450_500.0, -25_733.913, 1.0, 0.5, None, 0.5), (-0.030, 0.110), "shorter"),
    (WIDE, (0.0, 0.24), "rate"),
])
def test_what_it_refuses(wf, window, why):
    with pytest.raises(ValueError, match=why):
        dechirp_for(wf, window)


def test_an_interval_cut_at_the_sweeps_start_holds_every_sweep():
    """The source cuts intervals at the first sample after a sweep starts, up to
    one sample late: no sweep may be lost to that fraction."""
    d = dechirp_for(WF, (-0.030, 0.110))
    t0 = d.reference_s + 0.4 / d.sample_rate_hz
    x = scene([(0.0153, 1.0)], t0=t0)
    y, grid = radiod(x, d, t0=t0)
    de = detect_dechirped(y, dechirp=d, group=Group(WF, ("T",)), grid=grid)
    assert de.n_sweeps == 30
    want = ((0.0153 - t0) % 1.0) * 1e9
    assert len(de.arrivals) == 1 and abs(de.arrivals[0].tau_ns - want) < 1_000
