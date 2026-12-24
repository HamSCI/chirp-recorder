"""Two receivers at one site must report the same CODAR delays (core/agree.py).

It replaces agreement with codar-sounder as the retirement test: codar-sounder's
own times disagree between AC0G-B4 and AC0G-SIGMA by milliseconds (2026-12-16),
so nothing correct could pass against it."""
import math
import json
import random

import pytest

from chirp_recorder.core.agree import agree, health

G = "4.4505 -25.73"
SINCE, UNTIL = "2026-12-16T06:00:00Z", "2026-12-16T08:00:00Z"
N = 240                                                 # 30 s intervals in 2 h
PATHS = [15_320_000, 16_100_000, 32_400_000, 62_000_000, 68_700_000]


def stamp(i, off=0.0):
    s = 6 * 3600 + i * 30 + off
    return f"2026-12-16T{int(s // 3600):02d}:{int(s % 3600 // 60):02d}:{s % 60:06.3f}Z"


def station(name, *, seed, off=0.0, slip=lambda i: 0, keep=0.85, t6=lambda i: True,
            runs=lambda i: True, paths=PATHS, noise_ns=3_000):
    rng = random.Random(seed)
    out = []
    for i in range(N):
        if not runs(i):
            continue
        eng = {"t_level": "T6" if t6(i) else "", "channel": "4.4505MHz"}
        base = dict(time=stamp(i, off), reporter_id=name, duration_s=30.0, engineering=eng,
                    centre_hz=4450500.0, rate_hz_per_s=-25733.913)
        out.append({"table": "capture", **base})
        for d in paths:
            if rng.random() < keep:
                out.append({"table": "arrival", **base, "group_key": G, "level_db": 30.0,
                            "delay_ns": int(d + slip(i) + rng.gauss(0, noise_ns)) % 10**9})
    return out


def gate(v, name):
    return next(r for r in v.rows if r.name == name)


def test_two_good_receivers_pass():
    v = agree(station("A", seed=1), station("B", seed=2, off=0.7), since_iso=SINCE, until_iso=UNTIL)
    assert v.status == "pass", v.rows
    assert v.basis == "neighbour"
    assert abs(gate(v, "offset_us").value) < 1


def test_labels_that_slip_fail_even_when_every_arrival_is_there():
    v = agree(station("A", seed=1, slip=lambda i: 2_400_000 if i % 10 == 0 else 0),
              station("B", seed=2), since_iso=SINCE, until_iso=UNTIL)
    assert v.status == "fail"
    assert not gate(v, "slipped").passed
    assert gate(v, "slipped").value == pytest.approx(0.1, abs=0.02)


def test_a_constant_offset_fails():
    v = agree(station("A", seed=1, slip=lambda i: 20_000), station("B", seed=2),
              since_iso=SINCE, until_iso=UNTIL)
    assert v.status == "fail"
    assert gate(v, "offset_us").value == pytest.approx(-20, abs=2)


def test_a_constant_offset_wider_than_the_match_window_fails():
    v = agree(station("A", seed=1, slip=lambda i: 300_000), station("B", seed=2),
              since_iso=SINCE, until_iso=UNTIL)
    assert v.status == "fail"


def test_fading_alone_does_not_fail():
    """Each antenna misses 40 % of arrivals, at random: each receiver then
    repeats itself no better than it matches its neighbour."""
    v = agree(station("A", seed=1, keep=0.6), station("B", seed=2, keep=0.6),
              since_iso=SINCE, until_iso=UNTIL)
    assert v.status == "pass", v.rows


def test_receivers_that_hear_different_things_fail():
    v = agree(station("A", seed=1), station("B", seed=2, paths=[d + 7_000_000 for d in PATHS[:3]]),
              since_iso=SINCE, until_iso=UNTIL)
    assert v.status == "fail"


def test_a_quiet_band_is_insufficient_not_a_pass():
    v = agree(station("A", seed=1, paths=[]), station("B", seed=2, paths=[]),
              since_iso=SINCE, until_iso=UNTIL)
    assert v.status == "insufficient"


def test_a_neighbour_that_did_not_run_is_insufficient():
    v = agree(station("A", seed=1), [], since_iso=SINCE, until_iso=UNTIL)
    assert v.status == "insufficient"


def test_only_t6_intervals_are_compared():
    """Slips outside T6 carry no promise; they cost T6 share instead."""
    v = agree(station("A", seed=1, slip=lambda i: 5_000_000 if i < 10 else 0, t6=lambda i: i >= 10),
              station("B", seed=2), since_iso=SINCE, until_iso=UNTIL)
    assert v.status == "pass", v.rows
    assert gate(v, "t6_share").value == pytest.approx(230 / 240)


def test_health_passes_a_steady_station_with_no_neighbour():
    v = health(station("A", seed=1), since_iso=SINCE, until_iso=UNTIL)
    assert v.status == "pass"
    assert v.basis == "alone"


def test_health_on_a_quiet_band_is_insufficient():
    """It ran, and nothing shows whether its delays hold."""
    v = health(station("A", seed=1, paths=[]), since_iso=SINCE, until_iso=UNTIL)
    assert v.status == "insufficient"
    assert gate(v, "recorded").passed


def wander(i):
    return (i * 7_919_000) % 60_000_000                 # ms jumps every interval


def test_health_fails_labels_that_wander():
    v = health(station("A", seed=1, slip=wander), since_iso=SINCE, until_iso=UNTIL)
    assert v.status == "fail"
    assert not gate(v, "self_repeat").passed


def test_two_receivers_that_wander_together_fail():
    """Both near 0 at repeating themselves: the ratio alone would pass."""
    def mostly(i):
        return 0 if i % 12 < 2 else wander(i)
    v = agree(station("A", seed=1, slip=mostly), station("B", seed=2, slip=mostly),
              since_iso=SINCE, until_iso=UNTIL)
    assert gate(v, "repeat").passed
    assert v.status == "fail"


def test_a_channel_the_recorder_never_opened_fails():
    """B4 and SIGMA refused 26.251 MHz for want of headroom, and
    codar-sounder records it: retiring would lose the band."""
    v = health(station("A", seed=1), since_iso=SINCE, until_iso=UNTIL,
               channels=["4.4505MHz", "26.2510MHz"])
    assert v.status == "fail"
    assert gate(v, "recorded").value == 0


def test_health_fails_a_recorder_that_stopped():
    v = health(station("A", seed=1, runs=lambda i: i < 180), since_iso=SINCE, until_iso=UNTIL)
    assert v.status == "fail"
    assert gate(v, "recorded").value == pytest.approx(0.75, abs=0.01)


def test_health_fails_without_t6():
    v = health(station("A", seed=1, t6=lambda i: i % 2 == 0), since_iso=SINCE, until_iso=UNTIL)
    assert v.status == "fail"
    assert not gate(v, "t6_share").passed


def test_health_counts_each_channel():
    """One of two channels running half the night is not a full recording."""
    two = station("A", seed=1)
    for r in station("A", seed=3, runs=lambda i: i < 120):
        r["engineering"] = {**r["engineering"], "channel": "13.5MHz"}
        two.append(r)
    v = health(two, since_iso=SINCE, until_iso=UNTIL)
    assert gate(v, "recorded").value == pytest.approx(0.5, abs=0.01)
    assert v.status == "fail"


def test_agree_also_requires_health():
    v = agree(station("A", seed=1, runs=lambda i: i < 180), station("B", seed=2),
              since_iso=SINCE, until_iso=UNTIL)
    assert v.status == "fail"


def test_the_verdict_is_json():
    d = agree(station("A", seed=1, paths=[]), [], since_iso=SINCE, until_iso=UNTIL).to_dict()
    json.loads(json.dumps(d, allow_nan=False))
    assert d["basis"] == "neighbour"
    assert {"name", "value", "limit", "gating", "passed"} <= set(d["rows"][0])


def _slipped_by_trying_every_shift(a, b, period_ns):
    from chirp_recorder.core import agree as A

    def lined_up(s):
        return sum(abs(d) <= A.MATCH_NS for d in A._diffs([x + s for x in a], b, period_ns))
    need = max(3, math.ceil(0.6 * min(len(a), len(b))), lined_up(0) + 2)
    return any(abs(s) > A.MATCH_NS and lined_up(s) >= need
               for s in {A._wrap(y - x, period_ns) for x in a for y in b})


def test_the_shift_search_answers_as_trying_every_shift_would():
    from chirp_recorder.core import agree as A
    rng, period, seen = random.Random(1), 1_000_000, set()
    for _ in range(3000):
        a = [rng.randrange(period) for _ in range(rng.randint(3, 8))]
        move = rng.choice([0, 60_000, 499_990, -499_990, rng.randrange(period)])
        b = [(x + move + rng.randint(-60_000, 60_000)) % period
             for x in a if rng.random() < 0.8] + [rng.randrange(period)]
        want = _slipped_by_trying_every_shift(a, b, period)
        assert A._slipped(a, b, period) is want, (a, b)
        seen.add(want)
    assert seen == {True, False}


def test_a_crowded_interval_costs_its_square_not_its_fourth_power(monkeypatch):
    """The neighbour's rows come from another machine; a file crowded with
    arrivals must not hang the check."""
    from chirp_recorder.core import agree as A
    calls, real = [0], A._wrap

    def counted(ns, period_ns):
        calls[0] += 1
        return real(ns, period_ns)
    monkeypatch.setattr(A, "_wrap", counted)
    rng = random.Random(2)
    a, b = ([rng.randrange(1_000_000_000) for _ in range(40)] for _ in "ab")
    assert not A._slipped(a, b, 1_000_000_000)      # no shift ends the search early
    assert calls[0] <= 4 * 40 * 40


def dechirped(name, *, seed, start=2.04, keep=0.85, noise_ns=3_000):
    """radiod's dechirp: the interval opens part way into a second, and each
    arrival row carries the UTC second its echo arrived in (rows.py), so one
    interval's arrivals carry two seconds (AC0G-B4, 2026-12-23)."""
    rng = random.Random(seed)
    out = []
    for i in range(N):
        eng = {"t_level": "T6", "channel": "4.4505MHz", "dechirped_by": "radiod"}
        base = dict(reporter_id=name, duration_s=30.0, engineering=eng,
                    centre_hz=4450500.0, rate_hz_per_s=-25733.913)
        out.append({"table": "capture", **base, "time": stamp(i, start)})
        for d in PATHS:
            if rng.random() < keep:
                second = math.floor(start) + (1 if d < 60_000_000 else 0)
                out.append({"table": "arrival", **base, "time": stamp(i, second),
                            "group_key": G, "level_db": 30.0,
                            "delay_ns": int(d + rng.gauss(0, noise_ns)) % 10**9})
    return out


def test_a_dechirped_interval_whose_rows_carry_two_seconds_is_one_interval():
    v = health(dechirped("A", seed=1), since_iso=SINCE, until_iso=UNTIL)
    assert gate(v, "self_repeat").passed, v.rows
    assert v.status == "pass", v.rows


def test_a_dechirped_receiver_agrees_with_a_raw_neighbour():
    v = agree(dechirped("A", seed=1), station("B", seed=2), since_iso=SINCE, until_iso=UNTIL)
    assert v.status == "pass", v.rows
    assert abs(gate(v, "offset_us").value) < 1
