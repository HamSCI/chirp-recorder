"""Physics on the detector pool (prototype): a CPI's transmitters dechirped
in parallel give the same spots, in the same order, as one after another."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from chirp_recorder.physics import PhysicsStopgap


def _three(shifts=(0.0, 3_000.0, -3_000.0)):
    from chirp_recorder.core.catalogue import Transmitter
    from chirp_recorder.core.channels import ChannelPlan, groups_for
    from conftest import PHYS_TX
    txs = {f"TX{k}": Transmitter(id=f"TX{k}", kind="codar", centre_hz=4_463_000.0 + s,
                                 rate_hz_per_s=-25_733.913, period_s=1.0, sweep_bw_hz=25_734.0,
                                 lat=PHYS_TX[0], lon=PHYS_TX[1])
           for k, s in enumerate(shifts)}
    plan = ChannelPlan("4.4630MHz", "radiod.local", 4_463_000.0, 64_000,
                       groups_for(list(txs.values())))
    return plan, txs


def _run(tmp, x, start, split, physics_settings, pool):
    plan, txs = _three()
    settings = dict(physics_settings, tdma_offset_samples={t: 0 for t in txs})
    stop = PhysicsStopgap(plan, txs, settings=settings, output_dir=tmp,
                          reporter_id="AC0G/B4", radiod="b4", host_call="AC0G", host_grid="EM38")
    stop.pool = pool
    spots = []
    for iv, lab in split(x, start):
        spots += stop.feed(iv, lab).spots
    recs = {}
    for f in sorted(tmp.rglob("*.jsonl")):
        recs[str(f.relative_to(tmp))] = [json.loads(line) for line in f.read_text().splitlines()]
    return spots, recs


def _three_signal(synth_cpi):
    """The same path heard from each transmitter at its own offset from the centre."""
    x, start = synth_cpi()
    plan, _ = _three()
    n = np.arange(x.size)
    xs = sum((x * np.exp(2j * np.pi * s * n / plan.sample_rate_hz)).astype(np.complex64)
             for s in (0.0, 3_000.0, -3_000.0))
    return xs, start


def _strip(d):
    """Drop fields that name when a row was written rather than what it says."""
    return {k: v for k, v in d.items() if k not in ("written_at", "processed_at", "wall_time")}


def test_transmitters_on_a_pool_match_the_serial_run(
        tmp_path, synth_cpi, physics_settings, split_into_intervals):
    xs, start = _three_signal(synth_cpi)
    s_spots, s_recs = _run(tmp_path / "serial", xs, start, split_into_intervals,
                           physics_settings, None)
    with ThreadPoolExecutor(3) as pool:
        p_spots, p_recs = _run(tmp_path / "pool", xs, start, split_into_intervals,
                               physics_settings, pool)
    assert s_spots, "no spots on the serial run"
    assert [_strip(r) for r in s_spots] == [_strip(r) for r in p_spots]
    assert s_recs.keys() == p_recs.keys() and len(s_recs) == 3
    for k in s_recs:
        assert [_strip(r) for r in s_recs[k]] == [_strip(r) for r in p_recs[k]]


def test_one_failing_transmitter_leaves_the_others(
        tmp_path, monkeypatch, caplog, synth_cpi, physics_settings, split_into_intervals):
    from chirp_recorder.physics import pipeline as pl
    real = pl.TransmitterPipeline.process_cpi

    def flaky(self, *a, **k):
        if self.station_id == "TX1":
            raise RuntimeError("TX1 fault")
        return real(self, *a, **k)
    monkeypatch.setattr(pl.TransmitterPipeline, "process_cpi", flaky)
    xs, start = _three_signal(synth_cpi)
    with ThreadPoolExecutor(3) as pool:
        spots, recs = _run(tmp_path, xs, start, split_into_intervals, physics_settings, pool)
    assert {k.split("/")[1] for k in recs} == {"TX0", "TX2"}
    assert any("TX1 fault" in r.getMessage() for r in caplog.records)
