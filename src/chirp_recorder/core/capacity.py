"""Capacity before adding: admit only the channels this machine has room for.

read_headroom reads what the machine has free.  CPU pressure comes from the
units that compete with radiod and the clients: the worst `some avg60` among
the services under system.slice, skipping any cgroup set to CPUWeight=idle
(cpu.idle = 1).  Idle-weight work such as grape-daily waits by design, and
its waiting once filled the system-wide figure (AC0G-B4, 2026-12-15: 59 %
system-wide, radiod 6.5 %) and refused every start.  admit walks the plans in the
picker's order and keeps each one while the measured costs of the code version
fit inside LIMITS.  costs.toml holds the measured rows.
"""
from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from chirp_recorder.core.channels import ChannelPlan

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]

log = logging.getLogger(__name__)

COSTS_PATH = Path(__file__).resolve().parents[3] / "data" / "costs.toml"

LIMITS = {"cpu_psi_max": 10.0, "mem_psi_max": 5.0, "mem_floor_fraction": 0.15,
          "spare_cores": 1.0, "unit_mem_fraction": 0.8}


@dataclass(frozen=True)
class Headroom:
    online_cpus: int
    load1: float
    cpu_psi_some_avg60: float
    mem_psi_some_avg60: float
    mem_total: int
    mem_available: int
    unit_memory_max: Optional[int]
    # The unit whose pressure cpu_psi_some_avg60 holds; None means the
    # system-wide figure (no cgroup tree to read).
    cpu_psi_source: Optional[str] = None


@dataclass(frozen=True)
class ChannelCost:
    cores: float
    mem_bytes: int
    version: str
    measured: bool


def _psi_avg60(path: Path) -> float:
    """The `some` line's avg60; a missing file reads 0.0 (logged at WARNING)."""
    try:
        text = path.read_text()
    except OSError:
        log.warning("no pressure file %s; reading 0.0", path)
        return 0.0
    for line in text.splitlines():
        if line.startswith("some "):
            m = re.search(r"avg60=([0-9.]+)", line)
            if m:
                return float(m.group(1))
    log.debug("no 'some avg60' in %s; reading 0.0", path)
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


def _online_cpus() -> int:
    try:
        return len(os.sched_getaffinity(0)) or 1
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def _is_idle(cg: Path) -> bool:
    try:
        return (cg / "cpu.idle").read_text().strip() == "1"
    except OSError:
        return False


def _psi_file_avg60(path: Path) -> Optional[float]:
    try:
        text = path.read_text()
    except OSError:
        return None
    m = re.search(r"^some .*?avg60=([0-9.]+)", text, re.M)
    return float(m.group(1)) if m else None


def competing_cpu_pressure(cgroup_root: Path) -> Optional[tuple[float, str]]:
    """The worst cpu `some avg60` among the non-idle services under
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
            v = _psi_file_avg60(kid / "cpu.pressure")
            if v is not None and (best is None or v > best[0]):
                best = (v, kid.name)
    return best


def read_headroom(proc: Path = Path("/proc"), cgroup: Optional[Path] = None,
                  cgroup_root: Optional[Path] = None) -> Headroom:
    """cgroup_root defaults to /sys/fs/cgroup only when proc is the real
    /proc; a fake proc reads the system-wide cpu figure unless given a root."""
    if cgroup is None:
        cgroup = _own_cgroup()
    if cgroup_root is None and proc == Path("/proc"):
        cgroup_root = Path("/sys/fs/cgroup")
    meminfo = (proc / "meminfo").read_text()
    load1 = float((proc / "loadavg").read_text().split()[0])
    unit = competing_cpu_pressure(cgroup_root) if cgroup_root is not None else None
    if unit is None:
        cpu_psi, cpu_src = _psi_avg60(proc / "pressure" / "cpu"), None
    else:
        cpu_psi, cpu_src = unit
    return Headroom(
        online_cpus=_online_cpus(),
        load1=load1,
        cpu_psi_some_avg60=cpu_psi,
        cpu_psi_source=cpu_src,
        mem_psi_some_avg60=_psi_avg60(proc / "pressure" / "memory"),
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
    """``running``: channels this unit already records.  load1 and
    MemAvailable already hold their work, so their cost rows count only
    against the unit's memory.max (which they share with the new ones)."""
    if measure:
        return Admission(list(plans), [], True)
    if head.cpu_psi_some_avg60 > limits["cpu_psi_max"]:
        why = f"cpu pressure {head.cpu_psi_some_avg60:.1f} %"
        if head.cpu_psi_source:
            why += f" ({head.cpu_psi_source})"
        return Admission([], [(p, why) for p in plans], False)
    if head.mem_psi_some_avg60 > limits["mem_psi_max"]:
        why = f"memory pressure {head.mem_psi_some_avg60:.1f} %"
        return Admission([], [(p, why) for p in plans], False)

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
            elif head.load1 > head.online_cpus - limits["spare_cores"]:
                refused.append((plan, f"cpu headroom: load {head.load1:.2f} exceeds "
                                      f"{head.online_cpus} CPUs less "
                                      f"{limits['spare_cores']:g} spare"))
            elif head.mem_available < limits["mem_floor_fraction"] * head.mem_total:
                refused.append((plan, "memory headroom: free memory is below "
                                      f"{limits['mem_floor_fraction']:.0%} of total"))
            else:
                admitted.append(plan)   # the first plan opens, so it can be measured
                estimated = True
            continue
        c, m = cores + cost.cores, mem + cost.mem_bytes
        if head.load1 + c > head.online_cpus - limits["spare_cores"]:
            refused.append((plan, f"cpu headroom: load {head.load1:.2f} + {c:.2f} "
                                  f"cores exceeds {head.online_cpus} CPUs less "
                                  f"{limits['spare_cores']:g} spare"))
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
