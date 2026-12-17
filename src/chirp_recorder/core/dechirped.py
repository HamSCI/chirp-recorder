"""Detection on one interval of a channel that radiod has dechirped.

radiod follows the group's sweep and removes it (docs/DECHIRP.md).  Each echo
leaves as a steady tone, keyed by the transmitter's gate, at

    beat = -rate * u,     u = delay - reference

so one FFT over a sweep takes the place of the raw path's matched filter: a
frequency bin is a lag.  From that profile on, the steps and their thresholds
are detect.py's own: the gate fit, CLEAN with a joint fit, the null margin,
the half-band screen, the refine with the neighbours removed, Doppler, carrier
phase and scintillation.  The rows mean the same on both paths.

Three differences follow from how radiod makes the signal.

* An echo fills the frame only while the oscillator and the echo run the same
  sweep: u seconds are missing at one end.  Every template carries that loss.
* The oscillator turns over at the first 20 ms block after the sweep starts,
  not at the start itself.  The samples before it belong to the last sweep;
  the frame drops them, in the data and in the templates.
* radiod's filter removes the gate's lines that fall outside the passband, so
  a template holds only the lines inside it.

Pure function: no clock reads, no I/O.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from hamsci_dsp.chirp.clean import Component, clean, tag_ladder
from hamsci_dsp.chirp.screen import split_null_rates
from hamsci_dsp.chirp.waveform import fit_gate, samples_per_period

from chirp_recorder.core import detect as _d
from chirp_recorder.core import fft as _fft
from chirp_recorder.core.channels import Dechirp, Group, SweepGrid

PAD = 4                  # zero padding of the sweep FFT: about four lags a resolution cell
NULL_PAD = 2
FINE_PER_CELL = 32       # points per resolution cell where the delay is refined
FINE_CELLS = 0.8         # look this far either side of CLEAN's delay
GATE_LAG_MAX_S = 40e-3   # fit_gate's widest rung spacing
OVERLAP_FS_FACTOR = 2.5  # sample rate, over the sweep's width, of the overlap test's sidelobe table


class _Frame:
    """One sweep's time axis and delay grid, shared by data and templates."""

    def __init__(self, wf, d: Dechirp, frac: float, skip: int):
        self.wf, self.d = wf, d
        self.fs = float(d.sample_rate_hz)
        self.n = samples_per_period(wf, d.sample_rate_hz)
        self.t = (np.arange(self.n) + frac) / self.fs      # since the sweep's start
        self.mask = np.ones(self.n, np.float32)
        self.mask[:skip] = 0
        self.k = wf.rate_hz_per_s
        self.nfft = PAD * self.n
        self.du = self.fs / (abs(self.k) * self.nfft)      # seconds of delay per bin
        half = (d.window_s[1] - d.window_s[0]) / 2
        self.u0 = -half
        self.n_lag = int(np.floor(2 * half / self.du)) + 1
        self.lag_fs = 1.0 / self.du
        self.span_s = self.n_lag * self.du
        self._shift = np.exp(2j * np.pi * self.k * self.u0 * self.t).astype(np.complex64)
        step = np.arange(self.n_lag)
        self._bins = step if self.k < 0 else (-step) % self.nfft
        self._cache: dict = {}
        m = int(round(FINE_CELLS * FINE_PER_CELL)) + 1
        self.fine_step = 1.0 / wf.bandwidth_hz() / FINE_PER_CELL
        self.fine_steps = np.arange(-m, m + 1) * self.fine_step
        self._fine = (np.exp(2j * np.pi * self.k * (self.t - wf.period_s / 2)[:, None]
                             * self.fine_steps[None, :]) * self.mask[:, None]).astype(np.complex64)

    def profile(self, F, half=None) -> np.ndarray:
        """Mean power per lag of the window, over the sweeps in F."""
        w = self._shift * self.mask
        if half is not None:
            mid = self.t < self.wf.period_s / 2
            w = w * (mid if half == 0 else ~mid)
        x = np.zeros((F.shape[0], self.nfft), np.complex64)
        x[:, :self.n] = F * w[None, :]
        X = _fft.fft(x, axis=1)[:, self._bins]
        return _d._power(X)

    def tones(self, F, us) -> np.ndarray:
        """Complex response of every sweep at each delay `us`.  The phase is the
        carrier's at the sweep's middle, as the raw path's matched filter gives."""
        us = np.atleast_1d(np.asarray(us, float))
        t = self.t - self.wf.period_s / 2
        E = np.exp(2j * np.pi * self.k * t[:, None] * us[None, :]) * self.mask[:, None]
        return (F.astype(np.complex128) @ E) * np.exp(-1j * np.pi * self.k * us ** 2)[None, :]

    def fine_power(self, F, u_mid) -> np.ndarray:
        """Mean power on the fine grid u_mid + fine_steps."""
        near = np.exp(2j * np.pi * self.k * (self.t - self.wf.period_s / 2) * u_mid)
        return _d._power((F * near[None, :]).astype(np.complex64) @ self._fine)

    def template(self, wf, u) -> np.ndarray:
        """One noiseless sweep (1 x N) of a unit echo at u, as radiod sends it."""
        key = (wf.gate_period_s, float(u))
        if key in self._cache:
            return self._cache[key]
        P, k, t = wf.period_s, self.k, self.t
        here = (t >= u) if u >= 0 else (t < P + u)
        beat = -k * u
        if wf.gate_period_s is None:
            lines = [(0, 1.0 + 0j)]
        else:
            top = int((self.d.high_hz - self.d.low_hz) * wf.gate_period_s) + 1
            q = wf.gate_duty
            lines = [(m, q * np.sinc(m * q) * np.exp(-1j * np.pi * m * q))
                     for m in range(-top, top + 1)]
        g = np.zeros(self.n, complex)
        for m, c in lines:
            f = beat + (m / wf.gate_period_s if m else 0.0)
            if abs(c) < 1e-9 or not self.d.low_hz <= f <= self.d.high_hz:
                continue
            g += c * np.exp(2j * np.pi * (f * t - (m * u / wf.gate_period_s if m else 0.0)))
        out = (g * here)[None, :].astype(np.complex64)
        self._cache[key] = out
        return out

    def response(self, wf, tau_rel) -> np.ndarray:
        """A unit echo's profile over the window, peak 1; `tau_rel` from its first lag."""
        p = self.profile(self.template(wf, self.u0 + tau_rel))
        return p / p.max()

    def peak_power(self, wf, u) -> float:
        return float(np.abs(self.tones(self.template(wf, u), [u])[0, 0]) ** 2)


def _fit_gate(profile, wf, fr: _Frame):
    """fit_gate on the window.  Near an edge one rung of the pair lies outside;
    the other then stands for both."""
    n = profile.size
    i0 = int(np.argmax(profile))
    ext = int(np.ceil(GATE_LAG_MAX_S * fr.lag_fs)) * 4 + 4
    q = np.empty(n + 2 * ext)
    q[ext:ext + n] = profile
    med = float(np.median(profile))
    for out in (np.arange(-ext, 0), np.arange(n, n + ext)):
        mirror = 2 * i0 - out
        ok = (mirror >= 0) & (mirror < n)
        q[out + ext] = np.where(ok, profile[np.clip(mirror, 0, n - 1)], med)
    return fit_gate(q, wf, fr.lag_fs)


def _null_levels(F, wf, fr: _Frame) -> list:
    """Peak over median at sweep rates no radar uses: the chain's own floor."""
    t = fr.t - wf.period_s / 2
    out = []
    x = np.zeros((F.shape[0], NULL_PAD * fr.n), np.complex64)
    for k in split_null_rates(wf)[0]:
        x[:, :fr.n] = F * (fr.mask * np.exp(-1j * np.pi * (k - fr.k) * t ** 2))[None, :]
        p = _d._power(_fft.fft(x, axis=1))
        out.append(float(10 * np.log10(p.max() / np.median(p))))
    return out


def _half_band_db(halves, wf, fr: _Frame, tau_rel) -> float:
    """Level of the sweep's first half against its second, in dB, beyond what
    the echo's own missing end explains.  `halves`: the two half profiles."""
    i = int(round(tau_rel * fr.lag_fs))
    near = np.clip(np.arange(i - PAD, i + PAD + 1), 0, fr.n_lag - 1)
    g = fr.template(wf, fr.u0 + tau_rel)
    lv = []
    for half, p in enumerate(halves):
        model = fr.profile(g, half)[near].max()
        lv.append(10 * np.log10(p[near].max() / np.median(p) / model))
    return float(abs(lv[0] - lv[1]))


def _refined(F, wf, fr: _Frame, tau_rel, others) -> float:
    """detect._refined_tau on the sweep FFT: the peak of the power on a fine
    grid near CLEAN's delay, the other components' responses removed."""
    mid = fr.u0 + tau_rel
    p = fr.fine_power(F, mid)
    for tau_o, amp in others:
        u = fr.u0 + tau_o
        p = p - amp / fr.peak_power(wf, u) * fr.fine_power(fr.template(wf, u), mid)
    j = 1 + int(np.argmax(p[1:-1]))
    p = np.maximum(p, p[j] * 1e-6)
    a, b, c = np.log(p[j - 1]), np.log(p[j]), np.log(p[j + 1])
    den = a - 2 * b + c
    return float(tau_rel + fr.fine_steps[j] + fr.fine_step * (0.5 * (a - c) / den if den < 0 else 0.0))


def _components(profile, wf, fr: _Frame):
    """CLEAN's tagged components and their joint amplitudes."""
    comps, _ = clean(profile, wf, fr.lag_fs, floor_db=_d.FLOOR_DB, max_comp=_d.MAX_COMPONENTS,
                     response=lambda tau: fr.response(wf, tau), period_s=fr.span_s)
    comps = tag_ladder(comps, wf)
    if not comps:
        return [], []
    sig = profile - float(np.median(profile))
    A = np.stack([fr.response(wf, c.tau_s) for c in comps], axis=1)
    return comps, [float(a) for a in np.linalg.lstsq(A, sig, rcond=None)[0]]


def _frames(samples, grid: SweepGrid, n: int):
    """(F, frac, skip, first): whole sweeps as rows; the first sample's time
    after its sweep's start, in samples; how many samples to drop before every
    sweep's first new block; and the first row's start, in samples."""
    onset = float(grid.onset) % n
    if onset > n - 1:                    # the sweep starts within a sample before the interval
        onset -= n
    j0 = int(np.ceil(onset))
    m = max(0, (len(samples) - j0) // n)
    F = np.asarray(samples[j0:j0 + m * n], np.complex64).reshape(m, n)
    starts = j0 + n * np.arange(m)
    skip = int(((grid.block0 - starts) % grid.olen).max()) if m else 0
    return F, j0 - onset, skip, onset


def detect_dechirped(samples, *, dechirp: Dechirp, group: Group, grid: SweepGrid) -> _d.GroupResult:
    wf = group.waveform
    n = samples_per_period(wf, dechirp.sample_rate_hz)
    F, frac, skip, onset = _frames(samples, grid, n)
    m = F.shape[0]
    if m == 0:
        return _d.GroupResult(group, 0, float("nan"), float("nan"), None, [], {})
    fr = _Frame(wf, dechirp, frac, skip)
    P = wf.period_s
    base = onset / fr.fs + fr.u0         # seconds from the first sample to the window's first lag

    profile = fr.profile(F)
    gate = None
    if wf.gate_period_s is None:
        gate = _fit_gate(profile, wf, fr)
        if gate is not None:
            wf = replace(wf, gate_period_s=gate.period_s)
    nulls = _null_levels(F, wf, fr)
    null_max = float(max(nulls))
    comps, amps = _components(profile, wf, fr)
    halves = [fr.profile(F, h) for h in (0, 1)] if comps else []

    def doppler_free(c, hz):
        t = fr.t[None, :] + P * np.arange(m)[:, None]
        G = F * np.exp(-2j * np.pi * hz * t)
        cs, am = _components(fr.profile(G), wf, fr)
        radius = abs(hz / wf.rate_hz_per_s) + 1.0 / fr.lag_fs
        near = [x for x in cs if abs(x.tau_s - c.tau_s) <= radius]
        best = min(near, key=lambda x: abs(x.tau_s - c.tau_s), default=None)
        if best is None:
            return _refined(G, wf, fr, c.tau_s, ())
        return _refined(G, wf, fr, best.tau_s, _d._others(cs, am, best))

    def placed(tau_rel):
        return (base + tau_rel) % P

    rejected: dict = {}
    arrivals, kept = [], []
    dops: dict = {}
    for c in comps:
        if c.tag != "A":
            rejected["rung"] = rejected.get("rung", 0) + 1
            continue
        hb = _half_band_db(halves, wf, fr, c.tau_s)
        if hb > _d.HALF_BAND_MAX_DB:
            rejected["image"] = rejected.get("image", 0) + 1
            continue
        margin = c.level_db - null_max
        if margin < _d.MARGIN_DB:
            rejected["null"] = rejected.get("null", 0) + 1
            continue
        tau0 = _refined(F, wf, fr, c.tau_s, _d._others(comps, amps, c))
        v = fr.tones(F, [fr.u0 + tau0])[:, 0]
        at = Component(placed(c.tau_s), c.level_db, c.tag)
        a = _d._measure(at, v, wf, margin=margin, half_band=hb, tau0_s=placed(tau0),
                        doppler_free=lambda hz, c=c: placed(doppler_free(c, hz)))
        dops[id(c)] = a.doppler_hz
        kept.append(c)
        arrivals.append(a)
    fs_o = _overlap_fs(wf)
    arrivals = [replace(a, overlap_flag=_d._overlaps(c, comps, wf, fs_o, a.delay_sigma_ns, dops, m))
                for a, c in zip(arrivals, kept)]
    return _d.GroupResult(group, m, null_max, float(np.median(nulls)), gate, arrivals, rejected,
                          sum(a.overlap_flag for a in arrivals))


def _overlap_fs(wf) -> int:
    """A rate with whole samples per period for the overlap test's sidelobe table."""
    return int(np.ceil(OVERLAP_FS_FACTOR * wf.bandwidth_hz() / 4_000)) * 4_000
