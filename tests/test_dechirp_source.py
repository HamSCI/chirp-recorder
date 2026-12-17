"""The source on a channel radiod dechirps: command the sweep, watch it, place it.

SweptRadiod adds radiod's sweep to the suite's FakeRadiod.  It keeps radiod's
two counts apart: the A/D sample (what the sweep runs on) and INPUT_SAMPLES
against RTP_TIMESNAP (one block low, less the filter's delay), as
hamsci-dsp's tests/test_adc_index.py models them.  The signal it sends is the
tone an echo leaves under the sweep actually commanded.
"""
import json
import logging
from fractions import Fraction

import numpy as np
import pytest
from conftest import FakeRadiod, _doc, gps_ns_from_unix_ns
from hamsci_dsp.chirp.waveform import Waveform
from hamsci_dsp.t6_anchor import read_t6_anchor

from chirp_recorder.core.channels import ChannelPlan, Group, dechirp_for
from chirp_recorder.core.dechirped import detect_dechirped
from chirp_recorder.core.rows import rows_for_group
from chirp_recorder.core.source import RawChannelSource
from chirp_recorder.core.timing import Tie

WF = Waveform(4_450_500.0, -25_733.913, 1.0, None, None, 0.5)
GROUP = Group(WF, ("T",))
D = dechirp_for(WF, (-0.030, 0.110))
F_IN = 129_600_000
FIR = 648_001
UTC0_NS = 1_800_000_000 * 10**9 + 217_000_013      # UTC of A/D sample 0 of run 0
UTC0_S = (UTC0_NS % 10**9) / 1e9
MASK = 0xFFFFFFFF


class SweptRadiod(FakeRadiod):
    def __init__(self, *, tau=0.0153, forget_at=None, deaf=0, pairing_error=0,
                 anchor=True, gps_late_s=0.0, **kw):
        kw.setdefault("total_s", 8.0)
        super().__init__(rate=8_000, olen=160, **kw)
        self.tau = tau
        self.sweeps: list[tuple] = []      # commands received
        self.sweep = None
        self.forget_at = forget_at         # run-0 position where radiod drops the sweep
        self.deaf = deaf                   # ignore this many commands
        self.pairing_error = pairing_error
        self.utc0 = [UTC0_NS, UTC0_NS + 700 * 10**9 + 77_777_777]
        for r, u in zip(self.runs, self.utc0):
            # GPS_TIME stamps INPUT_SAMPLES, whose signal is adc_offset samples on
            r["epoch"] = (gps_ns_from_unix_ns(u) / 1e9 + gps_late_s
                          + (self.ilen - (FIR - 1) // 2) / F_IN)
        self.plan = ChannelPlan("4.4505MHz", "b4-status.local", WF.centre_hz, D.sample_rate_hz,
                                (GROUP,), dechirp=D)
        self.control.set_sweep = self._set_sweep
        self.anchor_on = anchor
        self.source = RawChannelSource(
            self.plan, interval_s=kw.get("interval_s", 1.0), control=self.control,
            stream_factory=self.stream_factory, queue_max=kw.get("queue_max", 1000),
            poll_period_s=None, poll_spacing_s=0.0, roll_s=3600.0, fit_wait_s=0.3,
            anchor_reader=self.anchor)

    # A/D sample whose signal opens the output sample at run-relative position pos
    def adc(self, pos):
        r = self.runs[self.current_run]
        return r["input0"] + self.ilen - (FIR - 1) // 2 + pos * self.ilen // self.olen

    def anchor_doc(self):
        r = self.current_run
        idx = float(self.runs[r]["input0"] + 5 * self.ilen)
        utc = self.utc0[r] + (Fraction(idx) + self.ilen - (FIR - 1) // 2) * 10**9 / F_IN
        return _doc(anchor_input_index=idx, anchor_utc_ns=round(utc), anchor_generation=r + 1,
                    verified_through_utc_ns=self.utc0[r] + 10**15,
                    input_epoch_gps_s=self.runs[r]["epoch"])

    def anchor(self):
        if not self.anchor_on:
            return None
        import datetime as dt
        doc = self.anchor_doc()
        now = int(dt.datetime.strptime(doc["updated_at"], "%Y-%m-%dT%H:%M:%SZ")
                  .replace(tzinfo=dt.timezone.utc).timestamp()) * 10**9
        self.path.write_text(json.dumps(doc))
        return read_t6_anchor(self.path, now_ns=now)

    def _set_sweep(self, ssrc, rate, period, duration=None, start=0.0):
        self.sweeps.append((rate, period, duration, start))
        if self.deaf:
            self.deaf -= 1
            return
        self.sweep = (rate, period, start % period)

    def _ensure(self, **kw):
        if self.current_run == 1 and len(self.ensure_calls) == 1:
            self.sweep = None              # the channel is a new one
        return super()._ensure(**kw)

    def _poll(self, ssrc, timeout=2.0):
        st = super()._poll(ssrc, timeout)
        if self.forget_at is not None and self.run_pos >= self.forget_at:
            self.forget_at = None
            self.sweep = None
        inp = st.frontend.input_samples
        st.filter_fir_length = FIR
        st.anchor_rtp = (st.rtp_timesnap - self.olen) & MASK
        st.anchor_input_sample = inp + self.pairing_error
        st.sweep_rate = st.sweep_period = st.sweep_duration = st.sweep_start = None
        st.sweep_epoch_sample = st.sweep_epoch_frac = None
        if self.sweep:
            rate, period, start = self.sweep
            st.sweep_rate, st.sweep_period, st.sweep_duration = rate, period, period
            st.sweep_start = start
            ps, ss = Fraction(period) * F_IN, Fraction(start) * F_IN
            x = inp - (FIR - 1) // 2 + ss
            e = (x // ps) * ps - ss
            st.sweep_epoch_sample = int(e // 1)
            st.sweep_epoch_frac = float(e % 1)
        return st

    def _factory(self, channel_info, on_packet, on_lost, on_break=None):
        def send(rtp, s):
            on_packet(rtp, self.tone(len(s)))
        return super()._factory(channel_info, send, on_lost, on_break)

    def tone(self, n):
        if not self.sweep:
            return np.full(n, 1e-3 + 0j, np.complex64)
        rate, period, start = self.sweep
        a = self.adc(self.run_pos)
        j = np.arange(n) / 8_000
        since = float((Fraction(a) / F_IN + Fraction(start)) % Fraction(period)) + j
        utc = float((Fraction(self.utc0[self.current_run]) / 10**9 + Fraction(a) / F_IN) % 1)
        u = ((utc - self.tau - (since[0] - 0.0) + 0.5) % 1.0) - 0.5     # -(delay - reference)
        since %= period
        x = np.exp(2j * np.pi * rate * u * (since - period / 2))
        rng = np.random.default_rng(self.run_pos)
        return (x + 0.05 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))).astype(np.complex64)


@pytest.fixture
def swept(tmp_path):
    def make(**kw):
        f = SweptRadiod(**kw)
        f.path = tmp_path / "t6-anchor.json"
        return f
    return make


def run(fake, n=None, wait_s=0.6):
    import threading
    from itertools import islice
    t = threading.Timer(wait_s, fake.source.stop)
    t.start()
    try:
        it = fake.source.intervals()
        return list(it if n is None else islice(it, n))
    finally:
        t.cancel()
        fake.source.stop()


def delay_s(fake, iv):
    """The row's delay: the whole path from interval to row, T6 label and all."""
    fake.current_run = 0 if iv.input_epoch_gps_s == pytest.approx(fake.runs[0]["epoch"], abs=1) else 1
    fake.anchor()
    doc_now = 1_800_000_000 * 10**9 + 10 * 10**9
    label = Tie(radiod_status="b4-status.local", anchor_path=fake.path,
                clock_ns=lambda: doc_now).label(iv)
    assert label.t_level == "T6"
    r = detect_dechirped(iv.samples, dechirp=D, group=GROUP, grid=iv.sweep)
    _, rows = rows_for_group(r, label=label, reporter_id="T", radiod="b4", channel=iv.channel,
                             duration_s=1.0, detector_version="t", input_epoch_gps_s=0.0,
                             interval_s=1.0, position_source="none")
    assert len(rows) == 1
    d = rows[0]["delay_ns"] / 1e9
    return d - 1 if d > 0.5 else d


def test_the_channel_is_asked_for_the_dechirped_band(swept):
    f = swept()
    run(f, 1)
    kw = f.ensure_calls[0]
    assert kw["sample_rate"] == 8_000 and kw["frequency_hz"] == D.start_hz
    assert (kw["low_edge"], kw["high_edge"]) == (D.low_hz, D.high_hz)


def test_the_sweep_starts_on_the_utc_second_plus_the_reference(swept):
    f = swept()
    run(f, 1)
    rate, period, duration, start = f.sweeps[0]
    assert (rate, period) == (WF.rate_hz_per_s, 1.0) and duration in (None, 1.0)
    # sweep time 0 at UTC = k + reference: start = UTC of A/D sample 0 less the reference
    want = (UTC0_S - D.reference_s) % 1.0
    assert abs(start - want) < 2e-8
    assert len(f.sweeps) == 1


@pytest.mark.parametrize("tau", [0.0153, -0.021, 0.0987])
def test_a_row_holds_the_echos_true_delay(swept, tau):
    f = swept(tau=tau, interval_s=2.0)
    ivs = run(f, 2)
    assert len(ivs) == 2
    for iv in ivs:
        assert abs(delay_s(f, iv) - tau) < 2e-6
        assert -1 < ((iv.sweep.onset + 4_000) % 8_000) - 4_000 <= 0     # cut at a sweep's start
        assert iv.sweep.olen == 160


def test_without_t6_radiods_own_clock_places_the_window_only(swept):
    """GPS_TIME 3 ms late moves the sweep 3 ms.  The delay must not move: it
    comes from where radiod says the sweep fell, and from the label."""
    f = swept(anchor=False, gps_late_s=0.003)
    iv = run(f, 1)[0]
    want = (UTC0_S + 0.003 - D.reference_s) % 1.0
    assert abs(f.sweeps[0][3] - want) < 1e-5
    f.anchor_on = True
    assert abs(delay_s(f, iv) - 0.0153) < 2e-6


def test_a_new_radiod_run_gets_its_own_sweep(swept):
    f = swept(restart_at_rtp=24_000, total_s=9.0)
    ivs = run(f)
    assert len(f.sweeps) == 2 and f.sweeps[0][3] != f.sweeps[1][3]
    runs = {round(iv.input_epoch_gps_s) for iv in ivs}
    assert len(runs) == 2
    for iv in ivs:
        assert abs(delay_s(f, iv) - 0.0153) < 2e-6


@pytest.mark.parametrize("at", range(24_000, 32_000, 1_600))
def test_a_sweep_radiod_forgets_is_commanded_again_and_the_gap_dropped(swept, caplog, at):
    caplog.set_level(logging.ERROR)
    f = swept(forget_at=at, poll_every=8)
    ivs = run(f)
    assert len(f.sweeps) == 2 and f.sweeps[0] == f.sweeps[1]
    assert f.source.stats["discarded"] >= 1
    assert len(ivs) >= 3
    for iv in ivs:
        assert abs(delay_s(f, iv) - 0.0153) < 2e-6
        assert np.abs(iv.samples).min() > 0.5             # no unswept stretch got through
    assert any("sweep" in r.getMessage() for r in caplog.records)


def test_an_interval_the_sweep_left_before_its_end_is_dropped(swept):
    """At one of these positions the unswept interval is whole before any poll
    shows the loss: only the spell can drop it."""
    dropped = []
    for at in range(24_000, 32_000, 1_600):
        f = swept(forget_at=at, poll_every=8)
        run(f)
        dropped.append(f.source.stats["sweep_dropped"])
    assert max(dropped) >= 1


def test_t6_that_comes_late_moves_a_badly_placed_sweep(swept):
    f = swept(anchor=False, gps_late_s=0.020, total_s=8.0)
    real = f._poll

    def poll(ssrc, timeout=2.0):
        if f.run_pos >= 20_000:
            f.anchor_on = True
        return real(ssrc, timeout)
    f.control.poll_status = poll
    ivs = run(f)
    assert len(f.sweeps) == 2
    assert abs(f.sweeps[1][3] - (UTC0_S - D.reference_s) % 1.0) < 2e-8
    for iv in ivs:
        assert abs(delay_s(f, iv) - 0.0153) < 2e-6


def test_a_lost_t6_anchor_leaves_the_sweep_alone(swept):
    f = swept(gps_late_s=0.020)
    real = f._poll

    def poll(ssrc, timeout=2.0):
        if f.run_pos >= 20_000:
            f.anchor_on = False
        return real(ssrc, timeout)
    f.control.poll_status = poll
    run(f)
    assert len(f.sweeps) == 1


def test_a_radiod_that_refuses_the_sweep_stops_the_source(swept):
    f = swept(deaf=100)
    with pytest.raises(RuntimeError, match="sweep"):
        run(f)


def test_a_radiod_that_pairs_its_counters_otherwise_is_refused(swept):
    f = swept(pairing_error=2_592_000)
    with pytest.raises(RuntimeError, match="counters"):
        run(f)
    assert f.sweeps == []


def test_a_raw_channel_is_never_swept(fake_radiod):
    src = fake_radiod(rate=64_000, interval_s=1.0)
    assert src.take(1)[0].sweep is None
