"""Daemon tests.  Sources are fakes; detection is stubbed so the tests run in
milliseconds.  Every coordinate is made up."""
import json
import logging
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from chirp_recorder import __version__
from chirp_recorder.config import load_instance
from chirp_recorder.core import daemon as dm
from chirp_recorder.core.capacity import Headroom
from chirp_recorder.core.detect import GroupResult
from chirp_recorder.core.source import Interval, StatusPair
from chirp_recorder.core.daemon import ChannelWorker, Daemon, applied_state_path

GiB = 1 << 30
calm = lambda: Headroom(8, 7.5, 0.0, 0.0, 16 * GiB, 12 * GiB, None)   # noqa: E731
COSTS = {__version__: {64_000: (0.5, 256 << 20), 96_000: (0.7, 300 << 20)}}   # pre-flight C21

TWO = """
[instance]
reporter_id = "AC0G/T15"
[station]
callsign = "AC0G"
grid_square = "EM38ww"
receiver_lat = 38.0
receiver_lon = -95.0
[paths]
output_dir = "{out}"
[processing]
interval_s = 30
[[channel]]
name = "c4463"
status = "omni-status.local"
centre_hz = 4463000
sample_rate_hz = 64000
transmitters = ["AGL1"]
[[channel]]
name = "c13475"
status = "omni-status.local"
centre_hz = 13475000
sample_rate_hz = 64000
transmitters = ["ACI1"]
"""


def make_cfg(tmp_path, extra=""):
    (tmp_path / "AC0G-T15.toml").write_text((TWO + extra).format(out=tmp_path / "out"))
    return load_instance("AC0G-T15", tmp_path)


@pytest.fixture
def two_channel_cfg(tmp_path):
    return make_cfg(tmp_path)


def with_capacity_measure(tmp_path):
    return make_cfg(tmp_path, "\n[capacity]\nmeasure = true\n")


def _iv(i, channel):
    return Interval(samples=np.zeros(64, dtype=np.complex64), first_rtp=i * 64,
                    first_input_index=float(i * 1000), input_samprate=129_600_000,
                    input_epoch_gps_s=1.7e9, channel=channel,
                    status_pair=StatusPair(1_400_000_000_000_000_000, 0, 64_000))


class FakeSources:
    """source_factory stand-ins.  run_for(n) waits until some worker has
    delivered n intervals; now is the clock afterwards."""

    def __init__(self):
        self.created: list = []
        self.workers = lambda: []
        self.now = time.monotonic()

    def _src(self, plan, n, fail):
        outer = self

        class Src:
            stats = {}

            def __init__(self):
                self.stop_evt = threading.Event()
                outer.created.append(plan.name)

            def intervals(self):
                if fail:
                    raise RuntimeError("radiod refused the channel")
                for i in range(n):
                    yield _iv(i, plan.name)
                self.stop_evt.wait()

            def stop(self):
                self.stop_evt.set()
        return Src()

    def ok(self, plan, *, interval_s):
        return self._src(plan, 5, False)

    def discarding(self, plan, *, interval_s):
        """A live source that discards every interval (SIGMA 2026-12-22:
        radiod's FFT ran late, each interval straddled a counter-map break)."""
        src = self._src(plan, 0, False)
        src.stats = {"discarded": 0, "queue_full": 0}
        return src

    def silent(self, plan, *, interval_s):
        return self._src(plan, 0, False)

    def fail_on(self, name):
        return lambda plan, *, interval_s: self._src(plan, 5, plan.name == name)

    def run_for(self, n, who=None):
        end = time.monotonic() + 5
        while time.monotonic() < end:
            ws = self.workers()
            if ws and all(w.stats["delivered"] >= n for w in ws if who is None or w.plan.name in who):
                break
            time.sleep(0.01)
        self.now = time.monotonic()


@pytest.fixture
def fake_sources(monkeypatch):
    def fake_detect(samples, *, fs, channel_centre_hz, group):
        return GroupResult(group, 3, -40.0, -45.0, None, [], {})
    monkeypatch.setattr(dm, "detect_group", fake_detect)
    return FakeSources()


@pytest.fixture
def made():
    out = []
    yield out
    for d in out:
        d.stop()


def build(made, fs, cfg, **kw):
    kw.setdefault("headroom_reader", calm)
    kw.setdefault("costs", COSTS)
    kw.setdefault("restart_delay_s", 0.05)
    kw.setdefault("sink_writers", ())
    d = Daemon(cfg, **kw)
    fs.workers = lambda: d.workers
    made.append(d)
    return d


def test_every_configured_channel_runs(two_channel_cfg, fake_sources, made):
    d = build(made, fake_sources, two_channel_cfg, source_factory=fake_sources.ok)
    d.start_workers()
    assert {w.plan.name for w in d.workers} == {"c4463", "c13475"}


def test_one_failing_channel_leaves_the_other(two_channel_cfg, fake_sources, made):
    d = build(made, fake_sources, two_channel_cfg, source_factory=fake_sources.fail_on("c4463"))
    d.start_workers()
    fake_sources.run_for(3, who={"c13475"})
    assert d.worker("c13475").stats["delivered"] >= 3
    assert d.worker("c4463").stats["failures"] >= 1
    assert d.worker("c4463").is_alive()          # it restarts its source


def test_failed_source_is_restarted(two_channel_cfg, fake_sources, made):
    d = build(made, fake_sources, two_channel_cfg, source_factory=fake_sources.fail_on("c4463"))
    d.start_workers()
    end = time.monotonic() + 3
    while d.worker("c4463").stats["restarts"] < 2 and time.monotonic() < end:
        time.sleep(0.01)
    assert d.worker("c4463").stats["restarts"] >= 2


def test_short_admission_says_so(two_channel_cfg, fake_sources, made, caplog):
    caplog.set_level(logging.INFO)
    d = build(made, fake_sources, two_channel_cfg, costs={}, source_factory=fake_sources.ok)
    d.start_workers()
    assert "records 1 of 2 channels" in caplog.text
    errs = [r for r in caplog.records if r.levelno == logging.ERROR]
    warns = [r for r in caplog.records if r.levelno == logging.WARNING
             and "c13475 refused" in r.getMessage()]
    assert len(errs) == 1 and len(warns) == 1
    assert any("c4463" in line and "64000" in line for line in d.startup_report())


def test_watchdog_waits_for_a_delivered_interval(two_channel_cfg, fake_sources, made):
    notes = []
    d = build(made, fake_sources, two_channel_cfg, source_factory=fake_sources.silent,
              notify=notes.append)
    d.tick(now=200.0)
    assert "WATCHDOG=1" not in notes
    d.start_workers()                       # workers exist, none delivers
    time.sleep(0.1)
    d.tick(now=time.monotonic())
    assert "WATCHDOG=1" not in notes


def test_watchdog_pets_when_a_worker_delivers(two_channel_cfg, fake_sources, made):
    notes = []
    d = build(made, fake_sources, two_channel_cfg, source_factory=fake_sources.ok,
              notify=notes.append)
    d.start_workers()
    fake_sources.run_for(1)
    d.tick(now=fake_sources.now)
    assert "WATCHDOG=1" in notes
    notes.clear()
    d.tick(now=fake_sources.now + 3 * 30 + 1)       # delivery now older than 3 x interval_s
    assert "WATCHDOG=1" not in notes


def test_watchdog_pets_while_a_live_source_discards_every_interval(
        two_channel_cfg, fake_sources, made, caplog):
    """SIGMA 2026-12-22: radiod's FFT ran late for minutes, every interval was
    discarded, nothing was delivered, and systemd killed a working process.
    A source that keeps accounting for its intervals is alive."""
    notes = []
    d = build(made, fake_sources, two_channel_cfg, source_factory=fake_sources.discarding,
              notify=notes.append)
    d.start_workers()
    end = time.monotonic() + 5
    while not all(w._source is not None for w in d.workers) and time.monotonic() < end:
        time.sleep(0.01)
    t = 1000.0
    for step in range(10):                  # 5 minutes of 30 s ticks, no delivery
        for w in d.workers:
            w._source.stats["discarded"] += 1
        d.tick(now=t + 30 * step)
    assert notes.count("WATCHDOG=1") == 10
    assert any(n.startswith("STATUS=") and "discard" in n for n in notes)
    assert sum("discard" in r.getMessage() and r.levelno == logging.WARNING
               for r in caplog.records) == 1        # one line per drought, not per tick


def test_watchdog_starves_once_discards_stop_too(two_channel_cfg, fake_sources, made):
    """No delivery and no discards past 3 x interval_s: the process is stuck."""
    notes = []
    d = build(made, fake_sources, two_channel_cfg, source_factory=fake_sources.discarding,
              notify=notes.append)
    d.start_workers()
    end = time.monotonic() + 5
    while not all(w._source is not None for w in d.workers) and time.monotonic() < end:
        time.sleep(0.01)
    for w in d.workers:
        w._source.stats["discarded"] += 1
    d.tick(now=1000.0)
    assert "WATCHDOG=1" in notes
    notes.clear()
    d.tick(now=1000.0 + 3 * 30 + 1)
    assert "WATCHDOG=1" not in notes


def test_discards_from_a_full_queue_do_not_pet_the_watchdog(two_channel_cfg, fake_sources, made):
    """A stuck worker lets its queue fill; the source then drops each interval
    and counts it as discarded and as queue_full.  That is not liveness."""
    notes = []
    d = build(made, fake_sources, two_channel_cfg, source_factory=fake_sources.discarding,
              notify=notes.append)
    d.start_workers()
    end = time.monotonic() + 5
    while not all(w._source is not None for w in d.workers) and time.monotonic() < end:
        time.sleep(0.01)
    for step in range(5):
        for w in d.workers:
            w._source.stats["discarded"] += 1
            w._source.stats["queue_full"] += 1
        d.tick(now=1000.0 + 30 * step)
    assert "WATCHDOG=1" not in notes


def test_ready_once_workers_start(two_channel_cfg, fake_sources, made):
    notes = []
    d = build(made, fake_sources, two_channel_cfg, source_factory=fake_sources.ok,
              notify=notes.append)
    assert "READY=1" not in notes
    d.start_workers()
    assert notes.count("READY=1") == 1


def test_no_worker_still_reports_ready_and_says_it_waits(two_channel_cfg, fake_sources, made):
    """B4 2026-12-15: a refused start exited 1 and systemd respawned it every
    5 s.  Refusal now keeps the process up, waiting, and says so."""
    notes = []
    hot = lambda: Headroom(8, 7.5, 50.0, 0.0, 16 * GiB, 12 * GiB, None)   # noqa: E731
    d = build(made, fake_sources, two_channel_cfg, headroom_reader=hot,
              source_factory=fake_sources.ok, notify=notes.append)
    d.start_workers()
    assert d.workers == [] and notes.count("READY=1") == 1
    assert any(n.startswith("STATUS=waiting") and "cpu pressure 50.0 %" in n for n in notes)


def test_measuring_needs_both_switches(tmp_path, fake_sources, made, caplog):
    caplog.set_level(logging.INFO)
    cfg = make_cfg(tmp_path)
    d = build(made, fake_sources, cfg, costs={}, source_factory=fake_sources.ok, measure=True)
    d.start_workers()
    assert len(d.workers) == 1                       # the flag alone changes nothing
    assert "measuring cost" not in caplog.text
    (tmp_path / "m").mkdir()
    cfg2 = with_capacity_measure(tmp_path / "m")
    d2 = build(made, fake_sources, cfg2, costs={}, source_factory=fake_sources.ok, measure=True)
    d2.start_workers()
    assert len(d2.workers) == 2
    warns = [r for r in caplog.records if r.levelno == logging.WARNING
             and "measuring cost: admission bypassed" in r.getMessage()]
    assert len(warns) == 1


def test_config_switch_alone_changes_nothing(tmp_path, fake_sources, made):
    cfg = with_capacity_measure(tmp_path)
    d = build(made, fake_sources, cfg, costs={}, source_factory=fake_sources.ok)
    d.start_workers()
    assert len(d.workers) == 1


def test_worker_writes_rows_with_the_interval_fields(two_channel_cfg, fake_sources, made):
    d = build(made, fake_sources, two_channel_cfg, source_factory=fake_sources.ok)
    d.start_workers()
    fake_sources.run_for(2)
    d.stop()
    files = list((two_channel_cfg.output_dir / "rows").glob("*.jsonl"))
    assert files
    rows = [json.loads(line) for f in files for line in f.read_text().splitlines()]
    cap = [r["row"] if "row" in r else r for r in rows]
    blob = json.dumps(cap)
    assert "input_epoch_gps_s" in blob and "interval_s" in blob and "precise" in blob


def test_physics_spots_go_through_the_row_writer():
    puts = []
    writer = SimpleNamespace(put=lambda *a, **k: puts.append((a, k)))
    spot = {"table": "spots"}
    phys = SimpleNamespace(feed=lambda iv, label: SimpleNamespace(spots=[spot]),
                           close=lambda: None)
    plan = SimpleNamespace(name="c", status="s", dechirp=None, centre_hz=4.463e6, sample_rate_hz=64000,
                           groups=())
    label = SimpleNamespace(delay_basis="radiod")
    w = ChannelWorker(plan, source_factory=None, tie=SimpleNamespace(label=lambda iv: label),
                      writer=writer, interval_s=30, reporter_id="X", version="1", physics=phys)
    w._handle(_iv(0, "c"))
    assert any(k.get("spots") == [spot] and a == (None, [], []) for a, k in puts)
    assert w.stats["spots"] == 1


def test_a_physics_failure_leaves_detection(fake_sources):
    writer = SimpleNamespace(put=lambda *a, **k: None)

    def boom(iv, label):
        raise RuntimeError("x")
    phys = SimpleNamespace(feed=boom, close=lambda: None)
    plan = SimpleNamespace(name="c", status="s", dechirp=None, centre_hz=4.463e6, sample_rate_hz=64000,
                           groups=())
    w = ChannelWorker(plan, source_factory=None,
                      tie=SimpleNamespace(label=lambda iv: SimpleNamespace(delay_basis="radiod")),
                      writer=writer, interval_s=30, reporter_id="X", version="1", physics=phys)
    w._handle(_iv(0, "c"))
    assert w.stats["delivered"] == 1


def test_applied_state_contents_and_rate_limit(two_channel_cfg, fake_sources, made, monkeypatch):
    d = build(made, fake_sources, two_channel_cfg, costs={}, source_factory=fake_sources.ok)
    d.start_workers()
    fake_sources.run_for(1, who={"c4463"})
    path = applied_state_path(two_channel_cfg.output_dir)
    assert path == two_channel_cfg.output_dir / "applied-state.json"
    t0 = fake_sources.now
    d.tick(now=t0)
    first = json.loads(path.read_text())
    chans = {c["name"]: c for c in first["channels"]}
    assert chans["c4463"]["admission"] == "admitted"
    assert chans["c4463"]["delay_basis"] == "radiod"
    assert chans["c13475"]["admission"] == "refused" and chans["c13475"]["refused_reason"]
    assert first["position_source"] == "precise"
    text = path.read_text()
    assert "38.0" not in text and "-95.0" not in text           # no coordinates
    writes = []
    real = dm.os.replace
    monkeypatch.setattr(dm.os, "replace", lambda a, b: (writes.append(b), real(a, b)))
    d.tick(now=t0 + 30)
    assert writes == []                                          # at most once a minute
    d.tick(now=t0 + 61)
    assert len(writes) == 1
    assert not list(path.parent.glob("*.tmp"))


def test_sighup_readmits_refused_and_sheds_none(two_channel_cfg, fake_sources, made):
    state = {"costs": {}}
    d = build(made, fake_sources, two_channel_cfg, costs=state["costs"],
              source_factory=fake_sources.ok)
    d.start_workers()
    first = d.worker("c4463")
    assert len(d.workers) == 1
    d._costs.update(COSTS)                    # a measured row arrives
    d.on_sighup()
    d._service_hup()
    assert {w.plan.name for w in d.workers} == {"c4463", "c13475"}
    assert d.worker("c4463") is first and first.is_alive()
    # now the machine is hot: nothing running is shed
    d.headroom_reader = lambda: Headroom(8, 7.5, 90.0, 0.0, 16 * GiB, 12 * GiB, None)
    d.on_sighup()
    d._service_hup()
    assert len(d.workers) == 2


def test_sighup_reads_the_log_level(two_channel_cfg, fake_sources, made, tmp_path):
    env = tmp_path / "x.env"
    env.write_text("CLIENT_LOG_LEVEL=ERROR\nCHIRP_RECORDER_LOG_LEVEL=debug\n")
    d = build(made, fake_sources, two_channel_cfg, source_factory=fake_sources.ok,
              env_files=[env])
    root = logging.getLogger()
    old = root.level
    try:
        d._reload_log_level()
        assert root.level == logging.DEBUG
    finally:
        root.setLevel(old)


def test_stop_joins_workers_and_closes_the_writer(two_channel_cfg, fake_sources, made):
    d = build(made, fake_sources, two_channel_cfg, source_factory=fake_sources.ok)
    d.start_workers()
    ws, wr = d.workers, d._writer
    d.stop()
    assert not any(w.is_alive() for w in ws) and not wr.is_alive()


# --- fix round 1 ---------------------------------------------------------------

def test_chain_delay_uses_the_radiod_id_not_the_status_name(tmp_path):
    from chirp_recorder.core.timing import chain_delay_from_env, radiod_id_for_status
    env = tmp_path / "coordination.env"
    env.write_text("RADIOD_BEE3_RX888_STATUS=bee3-rx888-status.local\n"
                   "RADIOD_BEE3_RX888_CHAIN_DELAY_NS=4250\n")
    rid = radiod_id_for_status("bee3-rx888-status.local", env)
    assert rid == "BEE3_RX888"
    assert chain_delay_from_env(rid, env) == 4250
    assert radiod_id_for_status("other-status.local", env) == "other-status"


def test_worker_gets_the_chain_delay(two_channel_cfg, fake_sources, made, tmp_path, monkeypatch):
    env = tmp_path / "coord.env"
    env.write_text("RADIOD_OMNI_STATUS=omni-status.local\nRADIOD_OMNI_CHAIN_DELAY_NS=777\n")
    from chirp_recorder.core import timing
    monkeypatch.setattr(timing, "COORDINATION_ENV", env)
    monkeypatch.setattr(timing.radiod_id_for_status, "__defaults__", (env,))
    monkeypatch.setattr(timing.chain_delay_from_env, "__defaults__", (env,))
    d = build(made, fake_sources, two_channel_cfg, source_factory=fake_sources.ok)
    d.start_workers()
    assert d.worker("c4463").tie.chain_delay_ns == 777


def test_arrivals_feed_the_phase_store(two_channel_cfg, fake_sources, made, monkeypatch):
    from chirp_recorder.core.detect import Arrival

    def det(samples, *, fs, channel_centre_hz, group):
        a = Arrival(tau_ns=1234, delay_sigma_ns=5.0, level_db=20.0, margin_db=9.0,
                    half_band_db=1.0, clean_tag="A", doppler_hz=None, phase_rate=None,
                    carrier_phase_rad=None, s4=None, sigma_phi_rad=None,
                    slow=tuple(complex(1, k) for k in range(4)))
        return GroupResult(group, 4, -40.0, -45.0, None, [a], {})
    monkeypatch.setattr(dm, "detect_group", det)
    d = build(made, fake_sources, two_channel_cfg, source_factory=fake_sources.ok)
    d.start_workers()
    fake_sources.run_for(2)
    d.stop()
    files = list((two_channel_cfg.output_dir / "phase").rglob("*.jsonl"))
    assert files
    rec = json.loads(files[0].read_text().splitlines()[0])
    assert rec["tau_ns"] == 1234 and len(rec["phase_rad"]) == 4


def test_zero_admitted_waits_instead_of_exiting(two_channel_cfg, fake_sources, made, caplog,
                                                monkeypatch):
    monkeypatch.setattr(dm.signal, "signal", lambda *a: None)   # run() off the main thread
    hot = lambda: Headroom(8, 7.5, 50.0, 0.0, 16 * GiB, 12 * GiB, None)   # noqa: E731
    d = build(made, fake_sources, two_channel_cfg, headroom_reader=hot,
              source_factory=fake_sources.ok)
    out = []
    t = threading.Thread(target=lambda: out.append(d.run()), daemon=True)
    t.start()
    time.sleep(0.3)
    assert t.is_alive()                      # it did not exit into a respawn loop
    assert "admitted no channel" in caplog.text
    d._stop_evt.set()
    t.join(timeout=10)
    assert out == [0]


def test_waiting_daemon_pets_the_watchdog(two_channel_cfg, fake_sources, made):
    notes = []
    hot = lambda: Headroom(8, 7.5, 50.0, 0.0, 16 * GiB, 12 * GiB, None)   # noqa: E731
    d = build(made, fake_sources, two_channel_cfg, headroom_reader=hot,
              source_factory=fake_sources.ok, notify=notes.append, clock=lambda: 0.0)
    d.start_workers()
    d.tick(now=10.0)
    assert "WATCHDOG=1" in notes


def test_a_daemon_recording_nothing_rechecks_every_minute(two_channel_cfg, fake_sources, made):
    """B4 2026-12-16: the doubling wait held the first channel off for hours."""
    calls = []

    def head():
        calls.append(1)
        return Headroom(8, 7.5, 50.0, 0.0, 16 * GiB, 12 * GiB, None)
    d = build(made, fake_sources, two_channel_cfg, headroom_reader=head,
              source_factory=fake_sources.ok, clock=lambda: 0.0)
    d.start_workers()
    for k in range(1, 11):
        d.tick(now=k * dm.READMIT_FIRST_S)
    assert len(calls) == 11


def test_the_daemon_measures_idle_before_it_admits(two_channel_cfg, fake_sources, made,
                                                   monkeypatch):
    """A short reading at the start, then a window the ticks keep filled."""
    seen = []

    class Meter:
        def sample(self):
            seen.append("sample")

        def idle_cores(self):
            return 6.0

    def head(*, idle_cores, **kw):
        seen.append(idle_cores)
        return calm()
    monkeypatch.setattr(dm, "IdleMeter", Meter)
    monkeypatch.setattr(dm, "read_headroom", head)
    monkeypatch.setattr(dm, "FIRST_IDLE_S", 0.0)
    d = build(made, fake_sources, two_channel_cfg, headroom_reader=None,
              source_factory=fake_sources.ok)
    d.start_workers()
    assert seen == ["sample", "sample", 6.0] and len(d.workers) == 2
    d.tick(now=1.0)
    assert seen[-1] == "sample"


def test_refused_channels_recheck_on_a_backoff(two_channel_cfg, fake_sources, made):
    """With one channel recording, the other waits at doubling steps."""
    reader = {"h": Headroom(8, 1.9, 0.0, 0.0, 16 * GiB, 12 * GiB, None)}
    calls = []

    def head():
        calls.append(1)
        return reader["h"]
    d = build(made, fake_sources, two_channel_cfg, headroom_reader=head,
              source_factory=fake_sources.ok, clock=lambda: 1000.0)
    d.start_workers()                         # first admission at t=1000
    assert len(calls) == 1 and len(d.workers) == 1
    reader["h"] = Headroom(8, 1.4, 0.0, 0.0, 16 * GiB, 12 * GiB, None)   # no room for c13475
    d.tick(now=1000.0 + dm.READMIT_FIRST_S - 1)
    assert len(calls) == 1                    # not yet
    d.tick(now=1000.0 + dm.READMIT_FIRST_S)
    assert len(calls) == 2                    # first re-check; next waits twice as long
    d.tick(now=1000.0 + dm.READMIT_FIRST_S + 2 * dm.READMIT_FIRST_S - 1)
    assert len(calls) == 2
    d.tick(now=1000.0 + 3 * dm.READMIT_FIRST_S)
    assert len(calls) == 3
    reader["h"] = calm()                      # the box calms down
    t = 1000.0 + 3 * dm.READMIT_FIRST_S
    for _ in range(20):                       # the step never passes the ceiling
        t += dm.READMIT_MAX_S
        d.tick(now=t)
        if len(d.workers) == 2:
            break
    assert {w.plan.name for w in d.workers} == {"c4463", "c13475"}


def test_failure_traceback_logged_once_per_spell(two_channel_cfg, fake_sources, made, caplog):
    d = build(made, fake_sources, two_channel_cfg, source_factory=fake_sources.fail_on("c4463"))
    d.start_workers()
    end = time.monotonic() + 3
    while d.worker("c4463").stats["failures"] < 3 and time.monotonic() < end:
        time.sleep(0.01)
    recs = [r for r in caplog.records if "c4463" in r.getMessage() and r.levelno == logging.ERROR
            and "failed" in r.getMessage()]
    assert len(recs) >= 3
    assert sum(1 for r in recs if r.exc_info) == 1


def test_bad_interval_keeps_the_source(two_channel_cfg, fake_sources, made, monkeypatch):
    failed = set()

    def det(samples, *, fs, channel_centre_hz, group):
        # The first interval on EACH channel fails: which worker thread calls
        # first is a race, so a single global first failure was flaky.
        if channel_centre_hz not in failed:
            failed.add(channel_centre_hz)
            raise ValueError("bad")
        return GroupResult(group, 3, -40.0, -45.0, None, [], {})
    monkeypatch.setattr(dm, "detect_group", det)
    d = build(made, fake_sources, two_channel_cfg, source_factory=fake_sources.ok)
    d.start_workers()
    fake_sources.run_for(2)
    w = d.worker("c4463")
    assert w.stats["failures"] >= 1 and w.stats["restarts"] == 0 and w.stats["delivered"] >= 2


def test_stop_before_source_is_known_and_put_after_close(two_channel_cfg, fake_sources, made):
    d = build(made, fake_sources, two_channel_cfg, source_factory=fake_sources.ok)
    d.start_workers()
    wr = d._writer
    d.stop()
    wr.put(None, [], [])
    assert wr.stats["put_after_close"] == 1
    w = ChannelWorker(d.cfg.channels[0], source_factory=fake_sources.ok, tie=None, writer=wr,
                      interval_s=30, reporter_id="X", version="1")
    n = len(fake_sources.created)
    w.stop()
    w.run()                                  # returns at once; no source is started
    assert len(fake_sources.created) == n


# ---- intervals wait for T6 confirmation (CODAR diagnosis 2026-12-10) ------------------------

class _HoldingTie:
    """decide() answers from a script: None (wait) until `ready` holds the interval's index."""
    def __init__(self):
        self.ready, self.finals = set(), []

    def decide(self, p, *, final=False):
        key = p.iv.first_rtp
        if final:
            self.finals.append(key)
            return SimpleNamespace(delay_basis="radiod", utc_ns=0, key=key)
        if key in self.ready:
            return SimpleNamespace(delay_basis="t6", utc_ns=0, key=key)
        return None


def _holding_worker(tie, handled):
    plan = SimpleNamespace(name="c", status="s", dechirp=None, centre_hz=4.463e6, sample_rate_hz=64000, groups=())
    w = ChannelWorker(plan, source_factory=None, tie=tie,
                      writer=SimpleNamespace(put=lambda *a, **k: None),
                      interval_s=30, reporter_id="X", version="1")
    w._handle = lambda iv, label=None: handled.append((iv.first_rtp, label.delay_basis))
    return w


def test_an_unconfirmed_interval_is_held_and_order_kept():
    tie, handled = _HoldingTie(), []
    w = _holding_worker(tie, handled)
    w._offer(_iv(0, "c"))
    w._offer(_iv(1, "c"))
    assert handled == []
    tie.ready |= {0, 64}
    w._offer(_iv(2, "c"))
    assert handled == [(0, "t6"), (64, "t6")]


def test_held_intervals_are_flushed_with_a_final_decision():
    tie, handled = _HoldingTie(), []
    w = _holding_worker(tie, handled)
    w._offer(_iv(0, "c"))
    w._offer(_iv(1, "c"))
    w._flush()
    assert handled == [(0, "radiod"), (64, "radiod")] and tie.finals == [0, 64]


def test_readmit_does_not_count_a_running_channel_twice(two_channel_cfg, fake_sources, made):
    """The idle time already lacks the running channel's work; adding its cost row on
    top refused the waiting channel for ever (review of 3fc6ab6, #9)."""
    # both channels cost 0.5 cores (64 kS/s); 1.9 idle less 1 spare = 0.9
    head = {"h": Headroom(4, 1.9, 0.0, 0.0, 16 * GiB, 12 * GiB, None)}
    d = build(made, fake_sources, two_channel_cfg, headroom_reader=lambda: head["h"],
              source_factory=fake_sources.ok)
    d.start_workers()                  # 0.5 fits; + 0.5 more does not
    assert [w.plan.name for w in d.workers] == ["c4463"]
    # 1.6 idle with c4463 at work
    head["h"] = Headroom(4, 1.6, 0.0, 0.0, 16 * GiB, 12 * GiB, None)
    d.readmit()                        # 0.5 fits; 0.5 + 0.5 would not
    assert {w.plan.name for w in d.workers} == {"c4463", "c13475"}


def test_readmit_still_counts_running_memory_against_the_unit_cap(
        two_channel_cfg, fake_sources, made):
    cap = int(256 * 2 * 0.9) << 20              # 80 % of it holds one channel
    head = {"h": Headroom(8, 7.5, 0.0, 0.0, 16 * GiB, 12 * GiB, cap)}
    d = build(made, fake_sources, two_channel_cfg, headroom_reader=lambda: head["h"],
              source_factory=fake_sources.ok)
    d.start_workers()
    assert [w.plan.name for w in d.workers] == ["c4463"]
    d.readmit()
    assert [w.plan.name for w in d.workers] == ["c4463"]


def test_a_dechirped_channel_runs_the_dechirped_detector(tmp_path, monkeypatch):
    """The worker hands the interval's sweep grid to the dechirped detector, and
    the rows say who removed the sweep."""
    from hamsci_dsp.chirp.waveform import Waveform

    from chirp_recorder.core.channels import ChannelPlan, Group, SweepGrid, dechirp_for
    from chirp_recorder.core.detect import GroupResult
    wf = Waveform(4_450_500.0, -25_733.913, 1.0, None, None, 0.5)
    d = dechirp_for(wf, (-0.030, 0.110))
    plan = ChannelPlan("4.4505MHz", "b4-status.local", wf.centre_hz, d.sample_rate_hz,
                       (Group(wf, ("T",)),), dechirp=d)
    grid = SweepGrid(onset=0.0, block0=0, olen=160)
    seen = {}

    def det(samples, *, dechirp, group, grid):
        seen.update(n=len(samples), dechirp=dechirp, group=group, grid=grid)
        return GroupResult(group, 1, 1.0, 0.5, None, [], {})

    monkeypatch.setattr(dm, "detect_dechirped", det)
    monkeypatch.setattr(dm, "detect_group", lambda *a, **k: pytest.fail("raw detector ran"))
    put = []
    w = dm.ChannelWorker(
        plan, source_factory=None, tie=None, interval_s=1.0, reporter_id="T", version="t",
        writer=type("W", (), {"put": lambda self, *a, **k: put.append(a)})())
    label = dm.Tie(radiod_status="x", anchor_path=tmp_path / "none").label(_swept_iv(grid))
    w._handle(_swept_iv(grid), label)
    assert seen == dict(n=8_000, dechirp=d, group=plan.groups[0], grid=grid)
    eng = put[0][0]["engineering"]
    assert eng["dechirped_by"] == "radiod" and eng["delay_window_ms"] == "-30:110"


def _swept_iv(grid):
    import dataclasses
    return dataclasses.replace(_iv(0, "4.4505MHz"), samples=np.zeros(8_000, np.complex64), sweep=grid)
