from chirp_recorder.core.capacity import (Headroom, IdleMeter, admit, cost_for, load_costs,
                                          read_headroom)
from chirp_recorder.core.catalogue import Transmitter
from chirp_recorder.core.channels import form_channels


def _plans(n):
    return [form_channels([Transmitter(f"T{i}", "codar", (4.4 + i) * 1e6, -25_733.913,
                                       1.0, 25_734, 40, -74)], "s")[0]
            for i in range(n)]


GiB = 1 << 30
COSTS = {"0.1.0": {64_000: (0.20, 300 << 20)}}
CALM = Headroom(8, 6.0, 1.0, 0.0, 16 * GiB, 10 * GiB, 2 * GiB)


def test_admits_what_fits():
    a = admit(_plans(3), CALM, COSTS, "0.1.0")
    assert len(a.admitted) == 3 and not a.estimated


def test_admit_refuses_under_pressure():
    hot = Headroom(14, 5.0, 42.0, 0.0, 16 * GiB, 10 * GiB, 2 * GiB)
    a = admit(_plans(2), hot, COSTS, "0.1.0")
    assert not a.admitted
    assert a.refused[0][1] == "cpu pressure 42.0 %"


def test_memory_pressure_refuses():
    hot = Headroom(8, 7.0, 0.0, 7.5, 16 * GiB, 10 * GiB, 2 * GiB)
    a = admit(_plans(1), hot, COSTS, "0.1.0")
    assert not a.admitted and "memory pressure 7.5" in a.refused[0][1]


def test_unit_memory_cap_limits_channels():
    a = admit(_plans(8), CALM, COSTS, "0.1.0")
    assert len(a.admitted) == 5


def test_no_unit_cap_means_no_unit_limit():
    head = Headroom(64, 64.0, 0.0, 0.0, 64 * GiB, 60 * GiB, None)
    assert len(admit(_plans(8), head, COSTS, "0.1.0").admitted) == 8


def test_cpu_headroom_limits_channels():
    head = Headroom(4, 1.5, 0.0, 0.0, 16 * GiB, 10 * GiB, None)
    costs = {"0.1.0": {64_000: (0.5, 1 << 20)}}
    # 0.5 n <= 1.5 idle less 1 spare  ->  one channel
    assert len(admit(_plans(4), head, costs, "0.1.0").admitted) == 1


def test_memory_floor_limits_channels():
    head = Headroom(64, 64.0, 0.0, 0.0, 10 * GiB, 2 * GiB, None)
    costs = {"0.1.0": {64_000: (0.1, 256 << 20)}}
    # 2048 - 256 n >= 1536  ->  two channels
    assert len(admit(_plans(5), head, costs, "0.1.0").admitted) == 2


def test_unmeasured_version_opens_one_channel():
    a = admit(_plans(3), CALM, {}, "0.1.0")
    assert len(a.admitted) == 1 and "no measured cost" in a.refused[0][1]
    assert a.refused[0][1] == "no measured cost for chirp-recorder 0.1.0"
    assert len(a.refused) == 2


def test_older_measurement_marks_estimate():
    assert cost_for("0.2.0", 64_000, COSTS).measured is False
    assert admit(_plans(1), CALM, COSTS, "0.2.0").estimated


def test_newest_older_version_wins_and_newer_ignored():
    costs = {"0.1.0": {64_000: (0.1, 1)}, "0.1.5": {64_000: (0.3, 2)},
             "0.3.0": {64_000: (0.9, 9)}}
    c = cost_for("0.2.0", 64_000, costs)
    assert (c.cores, c.version, c.measured) == (0.3, "0.1.5", False)
    assert cost_for("0.0.9", 64_000, costs) is None


def test_exact_version_is_measured():
    c = cost_for("0.1.0", 64_000, COSTS)
    assert (c.cores, c.mem_bytes, c.measured) == (0.20, 300 << 20, True)


def test_unmeasured_rate_borrows_the_next_rate_up():
    c = cost_for("0.1.0", 64_000, {"0.1.0": {96_000: (0.3, 400 << 20)}})
    assert (c.cores, c.measured) == (0.3, False)


def test_rate_above_every_measured_rate_has_no_cost():
    assert cost_for("0.1.0", 192_000, COSTS) is None


def test_estimated_rate_marks_admission_estimated():
    costs = {"0.1.0": {96_000: (0.3, 100 << 20)}}
    assert admit(_plans(1), CALM, costs, "0.1.0").estimated


def test_measuring_switch_admits_all_and_says_so():
    a = admit(_plans(4), CALM, {}, "0.1.0", measure=True)
    assert len(a.admitted) == 4 and a.estimated and not a.refused


def test_measuring_switch_still_refuses_nothing_even_when_hot():
    hot = Headroom(14, 0.0, 42.0, 0.0, 16 * GiB, 10 * GiB, 2 * GiB)
    assert len(admit(_plans(2), hot, COSTS, "0.1.0", measure=True).admitted) == 2


def test_to_dict_shape():
    d = admit(_plans(2), CALM, {}, "0.1.0").to_dict()
    assert d["admitted"] == [_plans(2)[0].name] and d["refused"][0][0] == _plans(2)[1].name
    assert d["estimated"] is True
    assert isinstance(d["refused"][0], list) and len(d["refused"][0]) == 2
    assert set(d) == {"admitted", "refused", "estimated"}


def test_load_costs_turns_string_rates_into_ints(tmp_path):
    p = tmp_path / "costs.toml"
    p.write_text('[versions."0.1.0".rates."64000"]\ncores = 0.2\nmem_mib = 300\n'
                 'measured_on = "B4"\nmeasured_at = "2026-11-20"\n')
    assert load_costs(p) == {"0.1.0": {64_000: (0.2, 300 << 20)}}


def test_shipped_costs_file_holds_the_measured_rows():
    # CPU from B4 and SIGMA on v3.98, memory after the caches shrank (2026-12-16).
    assert load_costs() == {"0.1.0": {64000: (0.45, 700 << 20),
                                      128000: (0.45, 700 << 20),
                                      192000: (0.94, 1879 << 20)}}


def _fake_proc(root, cpu_psi="12.50", mem_psi="3.25", omit_psi=False):
    (root / "pressure").mkdir(parents=True)
    if not omit_psi:
        (root / "pressure" / "cpu").write_text(
            f"some avg10=1.00 avg60=0.00 avg300={cpu_psi} total=1\n")
        (root / "pressure" / "memory").write_text(
            f"some avg10=0.00 avg60={mem_psi} avg300=0.00 total=1\n"
            "full avg10=0.00 avg60=9.99 avg300=0.00 total=1\n")
    (root / "meminfo").write_text("MemTotal:       16384000 kB\nMemFree: 1 kB\n"
                                  "MemAvailable:    8192000 kB\n")
    _stat(root, 0, 0)


def _stat(root, busy, idle, cpus=range(512)):
    """/proc/stat with every CPU at the same busy and idle jiffies."""
    (root / "stat").write_text("cpu  0 0 0 0 0 0 0 0 0 0\n" + "".join(
        f"cpu{c} {busy} 0 0 {idle} 0 0 0 0 0 0\n" for c in cpus) + "intr 1\n")


def test_read_headroom_fake_proc(tmp_path):
    _fake_proc(tmp_path / "proc")
    cg = tmp_path / "cg"
    cg.mkdir()
    (cg / "memory.max").write_text("2147483648\n")
    h = read_headroom(tmp_path / "proc", cg)
    assert (h.cpu_psi, h.mem_psi_some_avg60) == (12.5, 3.25)
    assert (h.mem_total, h.mem_available) == (16384000 * 1024, 8192000 * 1024)
    assert h.unit_memory_max == 2 << 30 and h.online_cpus >= 1


def test_read_headroom_max_and_missing_psi(tmp_path):
    _fake_proc(tmp_path / "proc", omit_psi=True)
    cg = tmp_path / "cg"
    cg.mkdir()
    (cg / "memory.max").write_text("max\n")
    h = read_headroom(tmp_path / "proc", cg)
    assert h.unit_memory_max is None
    assert (h.cpu_psi, h.mem_psi_some_avg60) == (0.0, 0.0)


def test_read_headroom_no_cgroup_files(tmp_path):
    _fake_proc(tmp_path / "proc")
    assert read_headroom(tmp_path / "proc", tmp_path / "nowhere").unit_memory_max is None


def test_unmeasured_first_plan_is_estimated_when_calm():
    a = admit(_plans(2), CALM, {}, "0.1.0")
    assert len(a.admitted) == 1 and a.estimated


def test_unmeasured_first_plan_refused_on_loaded_box():
    busy = Headroom(8, 0.5, 1.0, 0.0, 16 * GiB, 10 * GiB, 2 * GiB)
    a = admit(_plans(2), busy, {}, "0.1.0")
    assert not a.admitted and "idle" in a.refused[0][1]


def test_placeholder_cost_row_is_skipped(tmp_path):
    p = tmp_path / "costs.toml"
    p.write_text('[versions."0.1.0".rates."64000"]\ncores = 0.0\nmem_mib = 0\n'
                 'measured_on = ""\nmeasured_at = ""\n')
    assert load_costs(p) == {}


def test_missing_psi_logs_warning(tmp_path, caplog):
    _fake_proc(tmp_path / "proc", omit_psi=True)
    with caplog.at_level("WARNING"):
        read_headroom(tmp_path / "proc", tmp_path)
    assert any("pressure" in r.getMessage() and r.levelname == "WARNING"
               for r in caplog.records)


def test_version_reexported():
    import chirp_recorder
    from chirp_recorder import version
    assert version.__version__ == chirp_recorder.__version__


# --- B4 2026-12-15: idle-weight work is not contention ----------------------

def _cg(root, rel, psi, idle=None):
    d = root / rel
    d.mkdir(parents=True, exist_ok=True)
    (d / "cpu.pressure").write_text(
        f"some avg10=0.00 avg60=99.00 avg300={psi} total=1\n"
        "full avg10=0.00 avg60=0.00 avg300=0.00 total=1\n")
    if idle is not None:
        (d / "cpu.idle").write_text(f"{idle}\n")
    return d


def _b4_cgroups(root):
    """AC0G-B4 at 02:47Z: grape-daily (CPUWeight=idle) holds the system-wide
    figure near 60 %; radiod's unit reads 6.5 %, each client 2 % or less."""
    _cg(root, "system.slice", "58.00")
    _cg(root, "system.slice/grape-daily.service", "59.70", idle=1)
    _cg(root, "system.slice/radiod@ac0g-b4.service", "6.50", idle=0)
    _cg(root, r"system.slice/system-wspr\x2drecorder.slice", "2.00", idle=0)
    _cg(root, r"system.slice/system-wspr\x2drecorder.slice/wspr-recorder@AC0G-B4.service",
        "2.00", idle=0)
    _cg(root, "system.slice/chirp-recorder@AC0G-B4.service", "0.40", idle=0)


def test_cpu_pressure_skips_idle_weight_units(tmp_path):
    _fake_proc(tmp_path / "proc", cpu_psi="59.00")
    _b4_cgroups(tmp_path / "cgroot")
    h = read_headroom(tmp_path / "proc", tmp_path / "nowhere", cgroup_root=tmp_path / "cgroot",
                      idle_cores=4.0)
    assert h.cpu_psi == 6.5
    assert h.cpu_psi_source == "radiod@ac0g-b4.service"
    a = admit(_plans(1), h, COSTS, "0.1.0")
    assert len(a.admitted) == 1


def test_cpu_pressure_reads_units_inside_nested_slices(tmp_path):
    _fake_proc(tmp_path / "proc", cpu_psi="59.00")
    root = tmp_path / "cgroot"
    _b4_cgroups(root)
    _cg(root, r"system.slice/system-wspr\x2drecorder.slice/wspr-recorder@AC0G-B4.service",
        "31.00", idle=0)
    h = read_headroom(tmp_path / "proc", tmp_path / "nowhere", cgroup_root=root)
    assert (h.cpu_psi, h.cpu_psi_source) == (31.0, "wspr-recorder@AC0G-B4.service")
    a = admit(_plans(1), h, COSTS, "0.1.0")
    assert a.refused[0][1] == "cpu pressure 31.0 % (wspr-recorder@AC0G-B4.service)"


def test_cpu_pressure_skips_an_idle_slice_and_its_children(tmp_path):
    _fake_proc(tmp_path / "proc", cpu_psi="59.00")
    root = tmp_path / "cgroot"
    _b4_cgroups(root)
    _cg(root, "system.slice/batch.slice", "80.00", idle=1)
    _cg(root, "system.slice/batch.slice/rebuild.service", "80.00", idle=0)
    h = read_headroom(tmp_path / "proc", tmp_path / "nowhere", cgroup_root=root)
    assert h.cpu_psi == 6.5


def test_cpu_pressure_falls_back_to_system_wide_without_cgroups(tmp_path):
    _fake_proc(tmp_path / "proc", cpu_psi="12.50")
    h = read_headroom(tmp_path / "proc", tmp_path / "nowhere", cgroup_root=tmp_path / "none")
    assert (h.cpu_psi, h.cpu_psi_source) == (12.5, None)


# --- B4 2026-12-16: three hours refused on a machine with 5 cores idle -------

def test_a_burst_each_minute_does_not_refuse(tmp_path):
    """hf-timestd's WWV units burst at :10 of every minute; avg60 read 16 % then
    7 %, above 10 % for 40 s of each minute, and re-checks a whole number of
    minutes apart met the same phase for hours.  avg300 holds the mean."""
    _fake_proc(tmp_path / "proc")
    _cg(tmp_path / "cgroot", "system.slice/timestd-metrology@WWV_20000.service", "10.70")
    h = read_headroom(tmp_path / "proc", tmp_path / "nowhere", cgroup_root=tmp_path / "cgroot",
                      idle_cores=5.5)
    assert h.cpu_psi == 10.7
    assert len(admit(_plans(2), h, COSTS, "0.1.0").admitted) == 2


def test_idle_meter_counts_idle_cores_over_its_window(tmp_path):
    root = tmp_path / "proc"
    _fake_proc(root)
    t = [0.0]
    m = IdleMeter(root, cpus=range(8), clock=lambda: t[0], window_s=60)
    m.sample()
    assert m.idle_cores() is None                  # one reading says nothing
    t[0] = 5.0
    _stat(root, 250, 250)                          # each of 8 CPUs half idle
    m.sample()
    assert m.idle_cores() == 4.0


def test_idle_meter_forgets_readings_older_than_its_window(tmp_path):
    root = tmp_path / "proc"
    _fake_proc(root)
    t = [0.0]
    m = IdleMeter(root, cpus=range(4), clock=lambda: t[0], window_s=60)
    for k in range(40):                            # idle for 100 s, then busy
        t[0] = 5.0 * k
        _stat(root, max(0, 500 * (k - 20)), 500 * min(k, 20))
        m.sample()
    assert m.idle_cores() == 0.0


def test_idle_meter_reads_only_the_cpus_the_unit_may_use(tmp_path):
    root = tmp_path / "proc"
    _fake_proc(root)
    t = [0.0]
    m = IdleMeter(root, cpus={0, 1}, clock=lambda: t[0])
    m.sample()
    t[0] = 10.0
    (root / "stat").write_text("cpu  9 9 9 9\ncpu0 1000 0 0 0 0\ncpu1 0 0 0 600 400\n"
                               "cpu12 0 0 0 1000 0\n")
    m.sample()
    assert m.idle_cores() == 1.0                   # iowait is idle; CPU 12 is radiod's


def test_read_headroom_measures_idle_itself_when_given_none(tmp_path):
    root = tmp_path / "proc"
    _fake_proc(root)
    h = read_headroom(root, tmp_path, window_s=0.0, sleep=lambda s: _stat(root, 0, 100))
    assert h.idle_cores == h.online_cpus


def test_unread_idle_time_refuses_and_says_so():
    a = admit(_plans(1), Headroom(8, None, 0.0, 0.0, 16 * GiB, 10 * GiB, None), COSTS, "0.1.0")
    assert a.refused[0][1] == "cpu headroom: idle time not measured yet"


def test_both_channels_of_sigma_fit_the_unit_cap():
    """4.4505 and 26.251 MHz at 128 kS/s under MemoryMax=4G, on B4's own
    numbers (2026-12-16): least idle over a minute 3.7 cores, 3549 MiB free."""
    a, b = _plans(2)
    from dataclasses import replace
    plans = [replace(p, sample_rate_hz=128_000) for p in (a, b)]
    b4 = Headroom(12, 3.7, 10.7, 0.0, 11_968_072 << 10, 3549 << 20, 4 * GiB)
    assert len(admit(plans, b4, load_costs(), "0.1.0").admitted) == 2
