"""Does a receiver's chirp timing hold up?  The gate for retiring codar-sounder.

Two bases, both over one window of one receiver's own daily rows:

  neighbour  Two receivers at one site hear the same radars over the same
             paths, so their T6 delays must agree.  Where a second
             chirp-recorder stands beside this one, that is the test.
  alone      No neighbour: the recorder must have run, with T6 labels, and its
             delays must repeat from one interval to the next.  Labels that
             wander fail that; a constant error does not show, so that part
             rests on the stations that do have a neighbour.

Agreement with codar-sounder was the test until 2026-12-16.  It could not
work: on AC0G-B4 and AC0G-SIGMA that day codar-sounder's delays lined up
between the two receivers in 7 of 745 minutes and stood ms apart in 184,
while chirp-recorder's lined up in 1,366 of 1,396 half minutes and were
never shifted as a whole.

Fading sets how well two good receivers can agree.  At night each of those
two matched ITSELF half a minute later in only 73-76 % of arrivals, and the
other in 61-67 %.  So the share that agrees is judged against the receivers'
own repeatability, never against 100 %.

  recorded   gates  intervals recorded, of those the window holds
                    (the worst channel; one it never opened counts 0)
  t6_share   gates  recorded intervals labelled T6
  self_repeat gates share of arrivals found again one interval later
                    (codar-sounder: 0.1-1.4 %; chirp-recorder: 66-80 %)
  offset_us  gates  median difference of matched arrivals, neighbour - ours
  slipped    gates  shared intervals where moving every arrival by one
                    amount lines up clearly more of them: a wrong time label
  repeat     gates  share matched by the neighbour, over the share the less
                    steady of the two matches of itself one interval later
"""
from __future__ import annotations

import bisect
import math
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from chirp_recorder.core.compare import VerdictRow, _num, period_of

#: One sweep resolves 1/|rate*T| = 39 us in the 4.463 MHz group.
MATCH_NS = 50_000
MIN_RECORDED = 0.9
MIN_T6_SHARE = 0.9
MAX_OFFSET_US = 5.0
MAX_SLIPPED = 0.01
MIN_REPEAT = 0.75
#: Without this floor two receivers with wandering labels pass "repeat": a
#: share near 0 over a share near 0 (codar-sounder scored 12.9 on 2026-12-16).
MIN_SELF_REPEAT = 0.5
#: Fewer shared intervals with arrivals to compare say nothing (30 min of 30 s).
MIN_SHARED = 60


@dataclass(frozen=True)
class Agreement:
    basis: str              # "neighbour" | "alone"
    status: str             # "pass" | "fail" | "insufficient"
    rows: list              # [VerdictRow]
    shared: int = 0         # intervals with arrivals at both

    def to_dict(self) -> dict:
        return {"status": self.status, "basis": self.basis, "shared": self.shared,
                "rows": [{"name": r.name, "value": _num(r.value), "limit": _num(r.limit),
                          "gating": r.gating, "passed": r.passed} for r in self.rows]}


def _t(text: str) -> float:
    return datetime.fromisoformat(str(text).replace("Z", "+00:00")).timestamp()


def _eng(row: dict) -> dict:
    e = row.get("engineering")
    return e if isinstance(e, dict) else {}


def _is_t6(row: dict) -> bool:
    return _eng(row).get("t_level") == "T6"


def _wrap(ns: int, period_ns: int) -> int:
    return (ns + period_ns // 2) % period_ns - period_ns // 2


def _captures(rows) -> list:
    return [r for r in rows if r.get("table") == "capture"]


def _health_rows(rows, since_iso: str, until_iso: str, channels=()) -> list:
    per: dict = defaultdict(set, {str(c): set() for c in channels})
    length = 30.0
    caps = _captures(rows)
    for r in caps:
        length = float(r.get("duration_s") or length)
        per[_eng(r).get("channel", "")].add(str(r["time"]))
    want = max(1.0, (_t(until_iso) - _t(since_iso)) / length)
    recorded = min((len(v) / want for v in per.values()), default=0.0)
    t6 = sum(map(_is_t6, caps)) / len(caps) if caps else 0.0
    return [VerdictRow("recorded", min(1.0, recorded), MIN_RECORDED, True, recorded >= MIN_RECORDED),
            VerdictRow("t6_share", t6, MIN_T6_SHARE, True, t6 >= MIN_T6_SHARE)]


def _channel(row: dict):
    return _eng(row).get("channel") or row.get("centre_hz")


def _interval_starts(rows) -> dict:
    """{channel: sorted capture start times, s}."""
    out: dict = defaultdict(list)
    for r in _captures(rows):
        out[_channel(r)].append(_t(r["time"]))
    for v in out.values():
        v.sort()
    return out


def _interval_of(starts: list, t: float, length: float) -> float:
    """The start of the capture interval an arrival row stamped ``t`` belongs to.

    An arrival row carries the UTC second its echo arrived in (rows.py), not
    its interval's start.  A raw interval opens on a second, so its arrivals
    all carry that second.  A dechirped one opens part way into a second, and
    its later echoes carry the next (AC0G-B4, 2026-12-23: 2.04 s in, rows
    stamped :02 and :03).  So an arrival belongs to the last interval that
    opened at most one second after its stamp.  With no capture to place it,
    its own stamp stands."""
    i = bisect.bisect_right(starts, t + 1.0) - 1
    if i >= 0 and t - starts[i] < length:
        return starts[i]
    return t


def _by_time(rows) -> dict:
    """{group_key: [(interval start s, [delay_ns, ...])]}, T6 arrivals only,
    in order.  Arrivals group by their capture interval, not by the second
    each row carries (_interval_of)."""
    starts, length = _interval_starts(rows), _length(rows)
    d: dict = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r.get("table") == "arrival" and _is_t6(r):
            t = _interval_of(starts.get(_channel(r), []), _t(r["time"]), length)
            d[r["group_key"]][t].append(int(r["delay_ns"]))
    return {g: sorted(v.items()) for g, v in d.items()}


def _near(series: list, t: float, within: float) -> Optional[list]:
    i = bisect.bisect_left(series, (t,))
    best = min(series[max(0, i - 1):i + 1], key=lambda s: abs(s[0] - t), default=None)
    return best[1] if best is not None and abs(best[0] - t) <= within else None


def _diffs(a: list, b: list, period_ns: int) -> list:
    """For each arrival in ``a``, the nearest in ``b`` minus it."""
    return [min((_wrap(y - x, period_ns) for y in b), key=abs) for x in a]


def _slipped(a: list, b: list, period_ns: int) -> bool:
    """True when one common shift lines up at least 60 % of the shorter list
    (and three arrivals), and two more than no shift does."""
    at_rest = sum(abs(d) <= MATCH_NS for d in _diffs(a, b, period_ns))
    need = max(3, math.ceil(0.6 * min(len(a), len(b))), at_rest + 2)
    # Every shift that lines some pair up, with the arrival of ``a`` it moves.
    # A window 2*MATCH_NS wide slides over them, so the work grows with the
    # number of pairs; a lap either side closes the sweep period on itself.
    pairs = sorted((_wrap(y - x, period_ns), i) for i, x in enumerate(a) for y in b)
    laps = [(s + lap, i) for lap in (-period_ns, 0, period_ns) for s, i in pairs]
    held: Counter = Counter()
    lo = hi = 0
    for s, _ in pairs:
        while hi < len(laps) and laps[hi][0] <= s + MATCH_NS:
            held[laps[hi][1]] += 1
            hi += 1
        while laps[lo][0] < s - MATCH_NS:
            held[laps[lo][1]] -= 1
            if not held[laps[lo][1]]:
                del held[laps[lo][1]]
            lo += 1
        if abs(s) > MATCH_NS and len(held) >= need:
            return True
    return False


def _share(v: list) -> float:
    return sum(v) / len(v) if v else math.nan


def _repeats(by_group: dict, length: float) -> list:
    """For each arrival: does the next interval hold it too?"""
    out = []
    for g, series in by_group.items():
        p = round(period_of(g) * 1e9)
        for (t0, x), (t1, y) in zip(series, series[1:]):
            if t1 - t0 <= 1.5 * length:
                out += [abs(v) <= MATCH_NS for v in _diffs(x, y, p)]
    return out


def _length(rows) -> float:
    return next((float(r.get("duration_s") or 30.0) for r in _captures(rows)), 30.0)


def _self_repeat_row(value: float) -> VerdictRow:
    return VerdictRow("self_repeat", value, MIN_SELF_REPEAT, True, value >= MIN_SELF_REPEAT)


def _status(rows: list, enough: bool) -> str:
    """Too little heard to judge the delays reads "insufficient", but a
    recorder that did not run or held no T6 fails whatever it heard."""
    if not all(r.passed for r in rows if r.name in ("recorded", "t6_share")):
        return "fail"
    if not enough:
        return "insufficient"
    return "pass" if all(r.passed for r in rows if r.gating) else "fail"


def health(rows, *, since_iso: str, until_iso: str, channels=()) -> Agreement:
    """The "alone" verdict.  ``channels`` names those the config asks for."""
    out = _health_rows(rows, since_iso, until_iso, channels)
    again = _repeats(_by_time(rows), _length(rows))
    out.append(_self_repeat_row(_share(again)))
    return Agreement("alone", _status(out, len(again) >= MIN_SHARED), out)


def agree(ours, neighbour, *, since_iso: str, until_iso: str, channels=()) -> Agreement:
    """The "neighbour" verdict: ``ours`` and ``neighbour`` are two
    co-located receivers' capture and arrival rows over the same window."""
    rows = _health_rows(ours, since_iso, until_iso, channels)
    length = _length(ours)
    a, b = _by_time(ours), _by_time(neighbour)
    cross, offsets = [], []
    shared = judged = slipped = 0
    for g in a.keys() & b.keys():
        p = round(period_of(g) * 1e9)
        for t, x in a[g]:
            y = _near(b[g], t, length / 2)
            if y is None:
                continue
            shared += 1
            d = _diffs(x, y, p)
            cross += [abs(v) <= MATCH_NS for v in d]
            offsets += [v for v in d if abs(v) <= MATCH_NS]
            cross += [abs(v) <= MATCH_NS for v in _diffs(y, x, p)]
            if len(x) >= 3 and len(y) >= 3:
                judged += 1
                slipped += _slipped(x, y, p)
    off = statistics.median(offsets) / 1e3 if offsets else math.nan
    slip = slipped / judged if judged else math.nan
    own, theirs = _share(_repeats(a, length)), _share(_repeats(b, length))
    steady = min(own, theirs)
    repeat = _share(cross) / steady if cross and steady > 0 else math.nan
    rows += [_self_repeat_row(steady),
             VerdictRow("offset_us", off, MAX_OFFSET_US, True, abs(off) <= MAX_OFFSET_US),
             VerdictRow("slipped", slip, MAX_SLIPPED, True, slip <= MAX_SLIPPED),
             VerdictRow("repeat", repeat, MIN_REPEAT, True, repeat >= MIN_REPEAT),
             VerdictRow("matched", _share(cross), math.nan, False, True)]
    return Agreement("neighbour", _status(rows, judged >= MIN_SHARED), rows, shared)
