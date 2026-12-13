"""scout-replay on the SIGMA waterfall, and the scout verb when disabled.

The fixture holds 410 frames of SIGMA's fine channel cropped to 4.42-4.52
MHz (scripts/crop_scout_fixture.py makes it); frame times are packet
arrivals.  It carries no position.
"""
from __future__ import annotations

import json
from pathlib import Path

from chirp_recorder.cli import main
from tests.test_scout_settings import cfg_for

FIXTURE = Path(__file__).parent / "data" / "scout_sigma_4460k.npz"
CODAR_RATE_HZ_S = 25_730.0


def test_fixture_is_small():
    assert FIXTURE.stat().st_size < 1_000_000


def test_replay_finds_the_sigma_codar(capsys):
    assert main(["scout-replay", str(FIXTURE)]) == 0
    streaks = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    hits = [s for s in streaks
            if abs(abs(s["rate_hz_per_s"]) - CODAR_RATE_HZ_S) <= 0.02 * CODAR_RATE_HZ_S
            and s["period_s"] is not None and 0.9 <= s["period_s"] <= 1.1]
    assert hits, streaks
    # The fixture guards R11: the CODAR as replayed passes the runner's min_fit.
    from chirp_recorder.scout.runner import FINE
    assert max(h["fit_score"] for h in hits) >= FINE.min_fit, hits
    # ... and R16: it is wider than the runner's min_span_hz.
    assert all(h["span_hz"] >= FINE.min_span_hz for h in hits), hits


def test_disabled_exits_zero(tmp_path, capsys):
    cfg_for(tmp_path)
    assert main(["--etc", str(tmp_path), "scout", "AC0G-T7"]) == 0
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1 and "disabled" in out[0]


def test_dry_run_writes_no_files(tmp_path, capsys, monkeypatch):
    """--dry-run prints rows and opens no sink or JSONL."""
    import chirp_recorder.scout.runner as runner
    cfg = cfg_for(tmp_path, '\n[scout]\nenabled = true\n')
    built = {}

    class FakeScout:
        def __init__(self, settings, reporter_id, *, writer, **kw):
            built["writer"] = writer

        def run(self, stop, max_dwells=None):
            built["max_dwells"] = max_dwells
            built["writer"]("sweep", {"time": "2026-11-28T12:00:00.000Z"})

        def close(self):
            pass

    monkeypatch.setattr(runner, "Scout", FakeScout)
    monkeypatch.setattr(runner, "make_scout_writer",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("sink built")))
    assert main(["--etc", str(tmp_path), "scout", "AC0G-T7", "--dry-run", "--dwells", "2"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert json.loads(lines[-1]) == {"table": "sweep",
                                     "row": {"time": "2026-11-28T12:00:00.000Z"}}
    assert built["max_dwells"] == 2
    assert not (cfg.output_dir / "scout" / "rows").exists()


# --- the fold replay (host time: detection only, never phase) ---------------

AGL1_RATE_HZ_S = -25_734.0


def _fixture():
    import numpy as np
    with np.load(FIXTURE) as z:
        return (np.asarray(z["power_db"], dtype=float), np.asarray(z["t_s"], dtype=float),
                float(z["f0_hz"]), float(z["bin_hz"]))


def _agl1(peaks):
    return [p for p in peaks
            if abs(p.family.rate_hz_s - AGL1_RATE_HZ_S) <= 0.01 * abs(AGL1_RATE_HZ_S)
            and p.family.period_s == 1.0]


def _replay_fold(dwell_s):
    from chirp_recorder.scout.runner import replay_fold
    power, t_s, f0, bin_hz = _fixture()
    return replay_fold(power, t_s, f0_hz=f0, bin_hz=bin_hz, dwell_s=dwell_s)


def test_replay_finds_agl1_every_dwell():
    """R10: AGL1/AMAG's -25734@1 in every 12 s slice, in their bands, and
    each slice within 10 bins of the 45 s peak."""
    slices = _replay_fold(12.0)
    assert len(slices) >= 4
    ref = _agl1(_replay_fold(45.0)[0])
    assert ref, "no 45 s AGL1 peak"
    for i, peaks in enumerate(slices):
        hits = _agl1(peaks)
        assert hits, (i, peaks)
        best = max(hits, key=lambda p: p.sigma)
        assert 4.4376e6 - 3e3 <= best.freq_hz <= 4.4759e6 + 3e3, (i, best.freq_hz)
        assert abs(best.bin - ref[0].bin) <= 10, (i, best.bin, ref[0].bin)


def test_replay_never_reports_two_or_three_seconds():
    for peaks in _replay_fold(12.0) + _replay_fold(45.0):
        assert all(p.family.period_s not in (2.0, 3.0) for p in peaks), peaks


def test_replay_sigma_grows_with_dwell():
    """R11: CFAR sigma rises with dwell (measured 24.7 at 5 s, 31.6 at 45 s)."""
    s5 = max(p.sigma for p in _agl1(_replay_fold(5.0)[0]))
    s45 = max(p.sigma for p in _agl1(_replay_fold(45.0)[0]))
    assert s5 < s45, (s5, s45)
    assert s45 >= 25, s45


def test_replay_fold_drops_a_short_final_slice():
    power, t_s, f0, bin_hz = _fixture()
    from chirp_recorder.scout.runner import replay_fold
    assert len(replay_fold(power, t_s, f0_hz=f0, bin_hz=bin_hz, dwell_s=1000.0)) == 0


def test_scout_replay_fold_flag_prints_a_table(capsys):
    assert main(["scout-replay", "--fold", str(FIXTURE)]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines and all(len(x.split()) == 7 for x in lines), lines
    assert any(x.split()[2] == "-25734@1" for x in lines), lines


def test_replay_one_agl1_per_dwell_at_any_length_and_offset():
    """R22: a split sweep's two halves land a frame's sweep (~26 bins) off the
    nominal width apart on real frames; its wrap partner must still drop.  One
    -25734@1 peak per dwell at 8, 10 and 12 s, from several start offsets."""
    from chirp_recorder.scout.runner import replay_fold
    power, t_s, f0, bin_hz = _fixture()
    for dwell_s in (8.0, 10.0, 12.0):
        for skip in (0, 7, 13, 21):
            slices = replay_fold(power[skip:], t_s[skip:], f0_hz=f0, bin_hz=bin_hz,
                                 dwell_s=dwell_s)
            for i, peaks in enumerate(slices):
                assert len(_agl1(peaks)) == 1, (dwell_s, skip, i,
                                                [(p.bin, round(p.sigma, 1)) for p in _agl1(peaks)])
