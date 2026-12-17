"""Capacity before adding: admit only the channels this machine has room for.

read_headroom reads what the machine has free.  Free CPU is measured: the idle
time of the CPUs this unit may use (IdleMeter), over a whole minute where it
can.  The load average stood in for it until 2026-12-16 and counted every
short-lived thread: 10-25 on AC0G-B4 with 5.5 of its 12 client CPUs idle.

CPU pressure, a second guard, comes from the units that compete with radiod
and the clients: the worst `some avg300` among the services under system.slice, skipping any cgroup set to CPUWeight=idle
(cpu.idle = 1).  Idle-weight work such as grape-daily waits by design, and
its waiting once filled the system-wide figure (AC0G-B4, 2026-12-15: 59 %
system-wide, radiod 6.5 %) and refused every start.  Five minutes, not one:
work here comes in minute bursts, so avg60 depends on the second it is read
(16 % then 7 % on AC0G-B4, 2026-12-16), and re-checks a whole number of minutes
apart kept meeting the burst and refused for three hours.  admit walks the plans in the
picker's order and keeps each one while the measured costs of the code version
fit inside LIMITS.  costs.toml holds the measured rows.
"""
from __future__ import annotations

import logging
import os
import re
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional

from chirp_recorder.core.channels import ChannelPlan

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]

log = logging.getLogger(__name__)

COSTS_PATH = Path(__file__).resolve().parents[3] / "data" / "costs.toml"

LIMITS = {"cpu_psi_max": 25.0, "mem_psi_max": 5.0, "mem_floor_fraction": 0.15,
          "spare_cores": 1.0, "unit_mem_fraction": 0.8}


#: A one-shot reader (inventory, validate) watches the CPUs this long.
ONE_SHOT_WINDOW_S = 2.0


@dataclass(frozen=True)
class Headroom:
    online_cpus: int
    idle_cores: Optional[float]     # mean, of the CPUs this unit may use; None: not measured
    cpu_psi: float                  # `some avg300`
    mem_psi_some_avg60: float
    mem_total: int
    mem_available: int
    unit_memory_max: Optional[int]
    # The unit whose pressure cpu_psi holds; None means the
    # system-wide figure (no cgroup tree to read).
    cpu_psi_source: Optional[str] = None


@dataclass(frozen=True)
class ChannelCost:
    cores: float
    mem_bytes: int
    version: str
    measured: bool


def _psi(path: Path, window: str) -> float:
    """The `some` line's ``window`` (avg60, avg300); a missing file reads 0.0 (logged at WARNING)."""
    try:
        text = path.read_text()
    except OSError:
        log.warning("no pressure file %s; reading 0.0", path)
        return 0.0
    for line in text.splitlines():
        if line.startswith("some "):
            m = re.search(rf"{window}=([0-9.]+)", line)
            if m:
                return float(m.group(1))
    log.debug("no 'some %s' in %s; reading 0.0", window, path)
    return 0.0


def _meminfo_bytes(text: str, key: str) -> int:
    m = re.search(rf"^{key}:\s+(\d+)\s*kB", text, re.M)
    if not m:
        raise ValueError(f"meminfo has no {key}")
    return int(m.group(1)) * 1024


def _own_cgroup() -> Path:
    try:
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            parts = line.split(":", 2)
            if len(parts) == 3 and parts[0] == "0":
                return Path("/sys/fs/cgroup") / parts[2].lstrip("/")
    except OSError:
        pass
    return Path("/sys/fs/cgroup")


def _unit_memory_max(cgroup: Path) -> Optional[int]:
    try:
        raw = (cgroup / "memory.max").read_text().strip()
    except OSError:
        return None
    return None if raw == "max" or not raw.isdigit() else int(raw)


def _own_cpus() -> set[int]:
    try:
        return set(os.sched_getaffinity(0)) or {0}
    except (AttributeError, OSError):
        return set(range(os.cpu_count() or 1))


class IdleMeter:
    """Mean idle cores, among ``cpus``, over the last ``window_s`` seconds.

    Each sample() keeps one reading of /proc/stat; idle_cores() compares the
    newest with the oldest still in the window.  I/O wait counts as idle: the
    CPU is free.  Radiod's fenced CPUs stay out, because a unit kept off them
    cannot use them."""

    def __init__(self, proc: Path = Path("/proc"), cpus: Optional[Iterable[int]] = None, *,
                 window_s: float = 60.0, clock: Callable[[], float] = time.monotonic):
        self._stat = proc / "stat"
        self._cpus = set(cpus) if cpus is not None else _own_cpus()
        self._window_s = window_s
        self._clock = clock
        self._seen: deque = deque()         # (time, {cpu: (idle, total)})

    def sample(self) -> None:
        now, cpus = self._clock(), {}
        try:
            text = self._stat.read_text()
        except OSError as exc:
            log.warning("cannot read %s: %s", self._stat, exc)
            return
        for m in re.finditer(r"^cpu(\d+) (.*)$", text, re.M):
            if int(m[1]) in self._cpus:
                v = [int(x) for x in m[2].split()[:8]]     # guest time is inside user
                cpus[int(m[1])] = (sum(v[3:5]), sum(v))
        self._seen.append((now, cpus))
        while len(self._seen) > 2 and self._seen[1][0] <= now - self._window_s:
            self._seen.popleft()

    def idle_cores(self) -> Optional[float]:
        if len(self._seen) < 2:
            return None
        old, new = self._seen[0][1], self._seen[-1][1]
        idle, measured = 0.0, False
        for c in old.keys() & new.keys():
            total = new[c][1] - old[c][1]
            if total > 0:
                idle += (new[c][0] - old[c][0]) / total
                measured = True
        return idle if measured else None


def _is_idle(cg: Path) -> bool:
    try:
        return (cg / "cpu.idle").read_text().strip() == "1"
    except OSError:
        return False


def _psi_file_avg300(path: Path) -> Optional[float]:
    try:
        text = path.read_text()
    except OSError:
        return None
    m = re.search(r"^some .*?avg300=([0-9.]+)", text, re.M)
    return float(m.group(1)) if m else None


def competing_cpu_pressure(cgroup_root: Path) -> Optional[tuple[float, str]]:
    """The worst cpu `some avg300` among the non-idle services under
    system.slice, and that service's name.  A slice set to idle drops with
    everything inside it; another slice is walked into.  None when there is
    no such tree or no service in it reports pressure."""
    top = cgroup_root / "system.slice"
    if not top.is_dir():
        return None
    best: Optional[tuple[float, str]] = None
    stack = [top]
    while stack:
        here = stack.pop()
        try:
            kids = sorted(p for p in here.iterdir() if p.is_dir())
        except OSError:
            continue
        for kid in kids:
            if _is_idle(kid):
                continue
            if kid.name.endswith(".slice"):
                stack.append(kid)
                continue
            v = _psi_file_avg300(kid / "cpu.pressure")
            if v is not None and (best is None or v > best[0]):
                best = (v, kid.name)
    return best


def read_headroom(proc: Path = Path("/proc"), cgroup: Optional[Path] = None,
                  cgroup_root: Optional[Path] = None, *,
                  idle_cores: Optional[float] = None,
                  window_s: float = ONE_SHOT_WINDOW_S,
                  sleep: Callable[[float], None] = time.sleep) -> Headroom:
    """``idle_cores`` comes from the caller's IdleMeter; without it this call
    watches the CPUs for ``window_s`` itself.

    cgroup_root defaults to /sys/fs/cgroup only when proc is the real
    /proc; a fake proc reads the system-wide cpu figure unless given a root."""
    if cgroup is None:
        cgroup = _own_cgroup()
    if cgroup_root is None and proc == Path("/proc"):
        cgroup_root = Path("/sys/fs/cgroup")
    meminfo = (proc / "meminfo").read_text()
    cpus = _own_cpus()
    if idle_cores is None:
        meter = IdleMeter(proc, cpus)
        meter.sample()
        sleep(window_s)
        meter.sample()
        idle_cores = meter.idle_cores()
    unit = competing_cpu_pressure(cgroup_root) if cgroup_root is not None else None
    if unit is None:
        cpu_psi, cpu_src = _psi(proc / "pressure" / "cpu", "avg300"), None
    else:
        cpu_psi, cpu_src = unit
    return Headroom(
        online_cpus=len(cpus),
        idle_cores=idle_cores,
        cpu_psi=cpu_psi,
        cpu_psi_source=cpu_src,
        mem_psi_some_avg60=_psi(proc / "pressure" / "memory", "avg60"),
        mem_total=_meminfo_bytes(meminfo, "MemTotal"),
        mem_available=_meminfo_bytes(meminfo, "MemAvailable"),
        unit_memory_max=_unit_memory_max(cgroup),
    )


def load_costs(path: Optional[Path] = None) -> dict[str, dict[int, tuple[float, int]]]:
    with open(path or COSTS_PATH, "rb") as fh:
        doc = tomllib.load(fh)
    out: dict[str, dict[int, tuple[float, int]]] = {}
    for version, body in doc.get("versions", {}).items():
        rates = {int(rate): (float(row["cores"]), int(row["mem_mib"]) << 20)
                 for rate, row in body.get("rates", {}).items()}
        placeholders = [r for r, row in body.get("rates", {}).items()
                        if not row.get("measured_at")]
        for r in placeholders:
            rates.pop(int(r), None)
        if rates:
            out[version] = rates
    return out


def _vkey(version: str) -> tuple[int, ...]:
    return tuple(int(n) for n in re.findall(r"\d+", version))


def cost_for(version: str, sample_rate_hz: int, costs: dict) -> Optional[ChannelCost]:
    """The version's own row when measured; else the newest older version's.

    Within a version, a rate with no row takes the smallest measured rate at
    or above it.  Anything but an exact version-and-rate hit is an estimate.
    """
    def pick(rates: dict[int, tuple[float, int]], ver: str, exact_ver: bool):
        if sample_rate_hz in rates:
            cores, mem = rates[sample_rate_hz]
            return ChannelCost(cores, mem, ver, exact_ver)
        above = [r for r in rates if r >= sample_rate_hz]
        if not above:
            return None
        cores, mem = rates[min(above)]
        return ChannelCost(cores, mem, ver, False)

    if version in costs and (c := pick(costs[version], version, True)):
        return c
    want = _vkey(version)
    older = sorted((v for v in costs if v != version and _vkey(v) < want),
                   key=_vkey, reverse=True)
    for v in older:
        if c := pick(costs[v], v, False):
            return ChannelCost(c.cores, c.mem_bytes, v, False)
    return None


@dataclass(frozen=True)
class Admission:
    admitted: list[ChannelPlan]
    refused: list[tuple[ChannelPlan, str]]
    estimated: bool

    def to_dict(self) -> dict:
        return {"admitted": [p.name for p in self.admitted],
                "refused": [[p.name, why] for p, why in self.refused],
                "estimated": self.estimated}


def admit(plans: list[ChannelPlan], head: Headroom, costs: dict, version: str, *,
          limits: dict = LIMITS, measure: bool = False,
          running: tuple = ()) -> Admission:
    """``running``: channels this unit already records.  The idle
    time and MemAvailable already lack what they use, so their cost rows count only
    against the unit's memory.max (which they share with the new ones)."""
    if measure:
        return Admission(list(plans), [], True)
    if head.cpu_psi > limits["cpu_psi_max"]:
        why = f"cpu pressure {head.cpu_psi:.1f} %"
        if head.cpu_psi_source:
            why += f" ({head.cpu_psi_source})"
        return Admission([], [(p, why) for p in plans], False)
    if head.mem_psi_some_avg60 > limits["mem_psi_max"]:
        why = f"memory pressure {head.mem_psi_some_avg60:.1f} %"
        return Admission([], [(p, why) for p in plans], False)

    if head.idle_cores is None:
        return Admission([], [(p, "cpu headroom: idle time not measured yet") for p in plans],
                         False)
    free = head.idle_cores - limits["spare_cores"]
    spare = f"{limits['spare_cores']:g} spare"

    admitted: list[ChannelPlan] = []
    refused: list[tuple[ChannelPlan, str]] = []
    estimated = False
    cores = 0.0
    mem = 0
    unit_mem = 0
    for plan in running:
        cost = cost_for(version, plan.sample_rate_hz, costs)
        unit_mem += cost.mem_bytes if cost else 0
    for plan in plans:
        cost = cost_for(version, plan.sample_rate_hz, costs)
        if cost is None:
            if admitted:
                refused.append((plan, f"no measured cost for chirp-recorder {version}"))
            elif free < 0:
                refused.append((plan, f"cpu headroom: {head.idle_cores:.1f} of "
                                      f"{head.online_cpus} CPUs idle, less than {spare}"))
            elif head.mem_available < limits["mem_floor_fraction"] * head.mem_total:
                refused.append((plan, "memory headroom: free memory is below "
                                      f"{limits['mem_floor_fraction']:.0%} of total"))
            else:
                admitted.append(plan)   # the first plan opens, so it can be measured
                estimated = True
            continue
        c, m = cores + cost.cores, mem + cost.mem_bytes
        if c > free:
            refused.append((plan, f"cpu headroom: {c:.2f} cores needed; "
                                  f"{head.idle_cores:.1f} of {head.online_cpus} CPUs "
                                  f"idle, less {spare}"))
        elif head.mem_available - m < limits["mem_floor_fraction"] * head.mem_total:
            refused.append((plan, "memory headroom: free memory would fall below "
                                  f"{limits['mem_floor_fraction']:.0%} of total"))
        elif (head.unit_memory_max is not None
              and unit_mem + m > limits["unit_mem_fraction"] * head.unit_memory_max):
            refused.append((plan, "unit memory cap: channels would exceed "
                                  f"{limits['unit_mem_fraction']:.0%} of memory.max"))
        else:
            admitted.append(plan)
            cores, mem = c, m
            estimated = estimated or not cost.measured
    return Admission(admitted, refused, estimated)
