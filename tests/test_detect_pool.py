"""[processing] workers: an interval's groups on a thread pool (prototype).

The pool must not change what is written: rows in group order, then spots,
whatever order the groups finish in; and the detector itself must give the
same result on several threads at once as it does alone.
"""
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from chirp_recorder.config import MAX_WORKERS, load_instance
from chirp_recorder.core import daemon as dm
from chirp_recorder.core.channels import Group
from chirp_recorder.core.daemon import ChannelWorker
from chirp_recorder.core.detect import detect_group
from chirp_recorder.core.source import Interval, StatusPair
from hamsci_dsp.chirp.waveform import Waveform

WF_A = Waveform(4.463e6, -25_733.913, 1.0, None, 1945.6e-6, 0.5)
WF_B = Waveform(4.463e6, -25_733.913 + 60.0, 1.0, None, 1945.6e-6, 0.5)


def _groups(*names):
    return [SimpleNamespace(name=n, waveform=SimpleNamespace(period_s=1.0)) for n in names]


def _iv():
    return Interval(samples=np.zeros(64, dtype=np.complex64), first_rtp=0,
                    first_input_index=0.0, input_samprate=129_600_000,
                    input_epoch_gps_s=1.7e9, channel="c",
                    status_pair=StatusPair(1_400_000_000_000_000_000, 0, 64_000))


def _worker(monkeypatch, groups, pool, puts, spots=("s",)):
    """A worker whose detector sleeps a random while per group, so a pool
    finishes them out of order; rows_for_group tags each row with its group."""
    def fake_detect(samples, *, fs, channel_centre_hz, group):
        time.sleep(random.uniform(0.0, 0.05))
        return SimpleNamespace(group=group, arrivals=[], thread=threading.current_thread().name)

    def fake_rows(result, **kw):
        return {"group": result.group.name}, []
    monkeypatch.setattr(dm, "detect_group", fake_detect)
    monkeypatch.setattr(dm, "rows_for_group", fake_rows)
    writer = SimpleNamespace(put=lambda *a, **k: puts.append((a, k)))
    phys = SimpleNamespace(feed=lambda iv, label: SimpleNamespace(spots=list(spots)),
                           close=lambda: None)
    plan = SimpleNamespace(name="c", status="s", dechirp=None, centre_hz=4.463e6, sample_rate_hz=64000,
                           groups=tuple(groups))
    label = SimpleNamespace(delay_basis="radiod", utc_ns=1_700_000_000_000_000_000)
    return ChannelWorker(plan, source_factory=None, tie=SimpleNamespace(label=lambda iv: label),
                         writer=writer, interval_s=30, reporter_id="X", version="1",
                         physics=phys, pool=pool)


@pytest.mark.parametrize("workers", [1, 2, 4])
def test_rows_keep_group_order_and_spots_come_last(monkeypatch, workers):
    names = [f"g{i}" for i in range(6)]
    groups = _groups(*names)
    pool = ThreadPoolExecutor(workers) if workers > 1 else None
    try:
        for _ in range(5):
            puts = []
            w = _worker(monkeypatch, groups, pool, puts)
            w._handle(_iv())
            assert [a[0]["group"] for a, k in puts[:-1]] == names
            assert puts[-1][1].get("spots") == ["s"] and puts[-1][0] == (None, [], [])
            assert w.stats["delivered"] == 1 and w.stats["spots"] == 1
            assert w.stats["handle_s"] is not None and w.stats["handle_max_s"] >= w.stats["handle_s"]
    finally:
        if pool is not None:
            pool.shutdown()


def test_a_group_failure_still_fails_the_interval(monkeypatch):
    pool = ThreadPoolExecutor(2)
    try:
        puts = []
        w = _worker(monkeypatch, _groups("g0", "g1"), pool, puts)

        def boom(samples, *, fs, channel_centre_hz, group):
            if group.name == "g1":
                raise RuntimeError("bad group")
            return SimpleNamespace(group=group, arrivals=[])
        monkeypatch.setattr(dm, "detect_group", boom)
        with pytest.raises(RuntimeError, match="bad group"):
            w._handle(_iv())
        assert w.stats["delivered"] == 0
    finally:
        pool.shutdown()


def test_detector_on_threads_matches_serial(synth):
    """The real detector, two groups at once on a pool, equals the serial run."""
    x = synth(fs=64_000, arrivals=[(0.004120, 1.0), (0.042906, 0.5)], seconds=30, doppler_hz=0.2)
    groups = [Group(WF_A, ("A",)), Group(WF_B, ("B",))]
    run = lambda g: detect_group(x, fs=64_000, channel_centre_hz=4.463e6, group=g)  # noqa: E731
    serial = [run(g) for g in groups]
    with ThreadPoolExecutor(2) as ex:
        threaded = list(ex.map(run, groups))
    for s, t in zip(serial, threaded):
        assert s.n_sweeps == t.n_sweeps
        assert [a.tau_ns for a in s.arrivals] == [a.tau_ns for a in t.arrivals]
        assert [a.level_db for a in s.arrivals] == [a.level_db for a in t.arrivals]
        assert [a.doppler_hz for a in s.arrivals] == [a.doppler_hz for a in t.arrivals]


@pytest.mark.parametrize("value,ok", [("1", 1), ("4", 4), (str(MAX_WORKERS), MAX_WORKERS),
                                      ("0", None), (str(MAX_WORKERS + 1), None), ("2.5", None),
                                      ("true", None), ('"2"', None)])
def test_workers_setting_is_checked(tmp_path, value, ok):
    from chirp_recorder.config import ConfigError
    import test_daemon as td
    text = td.TWO.replace("[processing]\ninterval_s = 30\n",
                          f"[processing]\ninterval_s = 30\nworkers = {value}\n")
    assert f"workers = {value}" in text
    (tmp_path / "AC0G-T15.toml").write_text(text.format(out=tmp_path / "out"))
    if ok is not None:
        assert load_instance("AC0G-T15", tmp_path).workers == ok
    else:
        with pytest.raises(ConfigError, match="workers"):
            load_instance("AC0G-T15", tmp_path)


def test_workers_default_is_serial(tmp_path):
    import test_daemon as td
    assert td.make_cfg(tmp_path).workers == 1
