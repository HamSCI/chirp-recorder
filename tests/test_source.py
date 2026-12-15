import logging

import numpy as np
import pytest

from chirp_recorder.core import source as source_mod
from chirp_recorder.core.source import Interval, StatusPair

IN = 129_600_000
M32 = 2**32


def s32(x):
    x &= 0xFFFFFFFF
    return x - M32 if x >= 2**31 else x


def test_gap_discards_only_its_interval(fake_radiod):
    src = fake_radiod(rate=64_000, interval_s=1.0, drop_packets_at_rtp=[96_000])
    got = list(src.take(3))
    assert [round(i.first_rtp) for i in got] == [0, 128_000, 192_000]   # interval 64k-128k lost
    assert src.stats["discarded"] == 1


def test_index_never_counts_delivered_samples(fake_radiod):
    src = fake_radiod(rate=64_000, interval_s=1.0, drop_packets_at_rtp=[96_000])
    i0, i1 = list(src.take(2))
    assert i1.first_input_index - i0.first_input_index == 2 * 129_600_000


def test_half_sample_ratio_keeps_index_exact(fake_radiod):          # Review Focus 4
    src = fake_radiod(rate=128_000, interval_s=0.5, input_rate=129_600_000)
    a, b = list(src.take(2))
    assert b.first_input_index - a.first_input_index == 0.5 * 129_600_000
    assert a.first_input_index % 1 in (0.0, 0.5)


def test_new_radiod_run_starts_new_epoch(fake_radiod):
    src = fake_radiod(rate=64_000, interval_s=1.0, restart_at_rtp=200_000)
    eps = {i.input_epoch_gps_s for i in src.take(4)}
    assert len(eps) == 2 and src.stats["epochs"] == 2


def test_new_run_with_a_small_forward_jump_is_still_a_new_epoch(fake_radiod):
    # RTP lands 10 000 samples ahead of expectation: it looks like a gap, the
    # refit says otherwise.
    src = fake_radiod(rate=64_000, interval_s=1.0, restart_at_rtp=200_000,
                      restart_base=211_600)
    got = src.take(4)
    assert len({i.input_epoch_gps_s for i in got}) == 2
    assert src.stats["epochs"] == 2


@pytest.mark.parametrize("kw", [dict(drop_packets_at_rtp=[96_000]),
                                dict(restart_at_rtp=300_000)])
def test_interval_carries_its_status_pair(fake_radiod, kw):
    src = fake_radiod(rate=64_000, interval_s=1.0, **kw)
    got = src.take(4)
    assert len(got) == 4
    for iv in got:
        assert isinstance(iv, Interval) and isinstance(iv.status_pair, StatusPair)
        assert iv.status_pair.output_samprate == 64_000
        assert s32(iv.first_rtp - iv.status_pair.rtp_timesnap) >= 0


def test_interval_shape_and_samples(fake_radiod):
    src = fake_radiod(rate=64_000, interval_s=1.0)
    a, b = src.take(2)
    assert a.samples.shape == (64_000,) and a.samples.dtype == np.complex64
    assert a.channel == "4.4630MHz" and a.input_samprate == IN
    assert a.samples[0] == 0 and b.samples[0] == 64_000 and b.samples[-1] == 127_999
    with pytest.raises(Exception):
        a.first_rtp = 1                                    # frozen


def test_samples_per_interval_rounds(fake_radiod):
    src = fake_radiod(rate=96_000, interval_s=0.25)
    assert src.take(1)[0].samples.size == 24_000


def test_gap_logs_one_error_with_samples_lost(fake_radiod, caplog):
    caplog.set_level(logging.ERROR)
    src = fake_radiod(rate=64_000, interval_s=1.0, drop_packets_at_rtp=[96_000])
    src.take(3)
    errs = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errs) == 1 and "3200" in errs[0].getMessage()
    assert src.stats["gaps"] == 1


def test_rtp_wrap_inside_an_interval_is_no_gap(fake_radiod):
    src = fake_radiod(rate=64_000, interval_s=1.0, start_rtp=M32 - 32_000)
    got = src.take(3)
    assert [i.first_rtp for i in got] == [(M32 - 32_000 + k * 64_000) % M32 for k in range(3)]
    assert src.stats["gaps"] == 0 and src.stats["discarded"] == 0
    assert got[1].first_input_index - got[0].first_input_index == 129_600_000
    assert got[2].first_input_index - got[1].first_input_index == 129_600_000
    assert got[0].samples[0] == 0 and got[0].samples[32_000] == 32_000   # contiguous across the wrap


def test_rtp_wrap_across_a_gap(fake_radiod):
    start = M32 - 100_000
    # packet at start+96 000 is lost; the wrap falls at +100 000 inside the next interval
    src = fake_radiod(rate=64_000, interval_s=1.0, start_rtp=start,
                      drop_packets_at_rtp=[(start + 96_000) % M32])
    got = src.take(3)
    assert [i.first_rtp for i in got] == [start % M32, (start + 128_000) % M32,
                                          (start + 192_000) % M32]
    assert src.stats["gaps"] == 1 and src.stats["discarded"] == 1
    assert got[1].first_input_index - got[0].first_input_index == 2 * 129_600_000


def test_hourly_roll_forward_keeps_the_index(fake_radiod):
    rolled = fake_radiod(rate=64_000, interval_s=1.0, roll_s=2.0, total_s=8)
    plain = fake_radiod(rate=64_000, interval_s=1.0, roll_s=1e9, total_s=8)
    a, b = rolled.take(6), plain.take(6)
    assert rolled.stats["rolls"] >= 1 and plain.stats["rolls"] == 0
    assert [i.first_input_index for i in a] == [i.first_input_index for i in b]
    assert len({i.input_epoch_gps_s for i in a}) == 1


def test_full_queue_discards_whole_intervals(fake_radiod):
    src = fake_radiod(rate=64_000, interval_s=1.0, queue_max=2, total_s=8)
    got = src.take(2)
    assert [i.first_rtp for i in got] == [0, 64_000]
    assert all(i.samples.size == 64_000 for i in got)
    assert src.stats["discarded"] == 6 and src.stats["delivered"] == 2


def test_channel_is_asked_for_f32_and_the_usable_band(fake_radiod):
    src = fake_radiod(rate=64_000, interval_s=1.0)
    src.take(1)
    kw = src.fake.ensure_calls[0]
    assert kw["encoding"] == 4 and kw["sample_rate"] == 64_000
    assert kw["low_edge"] == -25_600 and kw["high_edge"] == 25_600
    assert kw["frequency_hz"] == 4.463e6


def test_default_control_carries_the_client_id(monkeypatch):
    seen = {}

    class C:
        def __init__(self, status, **kw):
            seen.update(status=status, **kw)

    import ka9q.control
    monkeypatch.setattr(ka9q.control, "RadiodControl", C)
    source_mod._make_control("radiod.local")
    assert seen == {"status": "radiod.local", "client_id": "chirp-recorder"}


# --- fix round 1 -----------------------------------------------------------

from types import SimpleNamespace

from ka9q.stream_quality import GapSource

RUN0_EPOCH, RUN1_EPOCH = 1.7e9, 1.7e9 + 500.0


def test_status_pair_is_a_recent_poll_at_or_before(fake_radiod):
    # polls follow the stream (one per 6400 samples), so the pair sits just
    # before the interval, never 8 blocks before a stream that has not begun
    src = fake_radiod(rate=64_000, interval_s=1.0, drop_packets_at_rtp=[96_000])
    for iv in src.take(3):
        age = s32(iv.first_rtp - iv.status_pair.rtp_timesnap)
        assert 0 <= age <= 6_400


def test_no_old_run_interval_carries_the_new_epoch(fake_radiod):
    # the reviewer's repro: a gap, then a radiod restart
    src = fake_radiod(rate=64_000, interval_s=1.0, drop_packets_at_rtp=[96_000],
                      restart_at_rtp=300_000)
    got = src.take_all()
    old = [i for i in got if i.first_rtp < 1_000_000]
    new = [i for i in got if i.first_rtp >= 1_000_000]
    assert [i.first_rtp for i in old] == [0, 128_000, 192_000]
    assert new, "the new run delivers"
    for i in old:
        assert abs(i.input_epoch_gps_s - RUN0_EPOCH) < 1.0
        assert abs(i.first_input_index - (1_000_000_000 + i.first_rtp * 2025)) < 1
        assert i.samples[0] == i.first_rtp
    for i in new:
        assert abs(i.input_epoch_gps_s - RUN1_EPOCH) < 1.0
        assert abs(i.first_input_index
                   - (3_000_000_000 + (i.first_rtp - 5_000_000) * 2025)) < 1
        assert i.samples[0] == i.first_rtp - 5_000_000
    assert src.stats["epochs"] == 2


def test_interval_with_no_pair_at_or_before_is_discarded_not_stamped(fake_radiod, caplog):
    # nothing can be polled before the first packet of a restarted run
    caplog.set_level(logging.ERROR)
    src = fake_radiod(rate=64_000, interval_s=1.0, restart_at_rtp=200_000)
    got = src.take_all()
    assert 5_000_000 not in [i.first_rtp for i in got]        # first run-1 interval
    assert 5_064_000 in [i.first_rtp for i in got]
    assert any("no status pair at or before rtp 5000000" in r.getMessage()
               for r in caplog.records)
    for i in got:
        assert s32(i.first_rtp - i.status_pair.rtp_timesnap) >= 0


def test_superseded_generation_without_a_map_is_discarded(fake_radiod, caplog):
    caplog.set_level(logging.ERROR)
    # no polls during the stream: generations 1 and 2 never get a map
    src = fake_radiod(rate=64_000, interval_s=1.0, drop_packets_at_rtp=[96_000],
                      restart_at_rtp=300_000, poll_every=0)
    got = src.take_all()
    # interval 0 is gen 0's, but no poll after it confirms gen 0's map held
    # through it, and gen 1 never fits a map to compare: it goes too
    assert [i.first_rtp for i in got] == []
    assert src.stats["epochs"] == 1
    # gen 0: interval 0 (unconfirmed); gen 1: 128k, 192k (superseded) and the
    # restart's partial (counted at the restart); gen 2 waits then is refused
    assert src.stats["discarded"] >= 6
    assert any("superseded" in r.getMessage() for r in caplog.records)


def test_restart_re_ensures_the_channel(fake_radiod):
    src = fake_radiod(rate=64_000, interval_s=1.0, restart_at_rtp=200_000)
    src.take_all()
    assert len(src.fake.ensure_calls) == 2 and src.stats["restarts"] == 1
    gap = fake_radiod(rate=64_000, interval_s=1.0, drop_packets_at_rtp=[96_000])
    gap.take_all()
    assert len(gap.fake.ensure_calls) == 1          # a gap leaves the channel alone


def test_silence_re_ensures_the_channel(fake_radiod):
    # polls run during the stream: an interval is labelled only once a later
    # poll confirms its map, and this test's clock never moves on its own
    src = fake_radiod(rate=64_000, interval_s=1.0, poll_every=2)
    import time
    now = [time.monotonic()]
    src.source._clock = lambda: now[0]
    src.source._silence_s = 10.0
    src.take(1)
    src.source._started = True
    src.source._stopped.clear()
    before = len(src.fake.ensure_calls)
    now[0] += 30.0
    src.source.poll_once()
    assert len(src.fake.ensure_calls) == before + 1


def test_stop_removes_the_channel_and_closes_control(fake_radiod):
    src = fake_radiod(rate=64_000, interval_s=1.0)
    src.take(1)
    assert src.fake.removed == [0x1234] and src.fake.closed
    assert src.fake.ensure_calls[0]["lifetime"] == src.source.LIFETIME_FRAMES
    src.source.stop()                                  # idempotent
    assert src.fake.removed == [0x1234]


def test_poller_refreshes_the_lifetime(fake_radiod):
    src = fake_radiod(rate=64_000, interval_s=1.0)
    src.take_all()
    assert src.fake.lifetimes and src.fake.lifetimes[0] == (0x1234, 3000)


# --- _KaStream (I4) ----------------------------------------------------------

class _Cls:
    def __init__(self, channel, on_samples):
        self.on_samples = on_samples


def _ka(log_calls):
    from chirp_recorder.core.source import _KaStream
    return _KaStream(None, lambda r, s: log_calls.append(("pkt", r, len(s))),
                     lambda r, n, d: log_calls.append(("lost", r, n, tuple(d))),
                     _stream_cls=_Cls)


def _q(rtp0, start, gaps=()):
    return SimpleNamespace(delivered_rtp_start=rtp0, batch_start_sample=start,
                           batch_gaps=list(gaps))


def _gap(src, pos, dur):
    return SimpleNamespace(source=src, position_samples=pos, duration_samples=dur)


def _batch(n, *zero_spans):
    a = np.ones(n, np.complex64) * (1 + 2j)
    for off, ln in zero_spans:
        a[off:off + ln] = 0
    return a


def test_kastream_gap_costs_only_its_span():
    calls = []
    ka = _ka(calls)
    ka._on_samples(_batch(1000, (300, 200)),
                   _q(5_000, 100, [_gap(GapSource.NETWORK_LOSS, 400, 200)]))
    assert calls == [("pkt", 5_000, 300), ("lost", 5_300, 200, (200,)),
                     ("pkt", 5_500, 500)]


def test_kastream_ignores_a_wrong_reported_position():
    # ka9q-python 3.27.0 reports positions late after a loss: here by 200
    calls = []
    ka = _ka(calls)
    ka._on_samples(_batch(1000, (300, 200)),
                   _q(5_000, 100, [_gap(GapSource.NETWORK_LOSS, 600, 200)]))
    assert calls == [("pkt", 5_000, 300), ("lost", 5_300, 200, (200,)),
                     ("pkt", 5_500, 500)]


def test_kastream_reported_gap_without_a_zero_run_condemns_the_batch():
    calls = []
    ka = _ka(calls)
    ka._on_samples(_batch(500),
                   _q(3_000, 0, [_gap(GapSource.NETWORK_LOSS, 9_999, 50)]))
    assert calls == [("lost", 3_000, 500, (50,))]


def test_kastream_run_count_disagreement_condemns_the_batch():
    calls = []
    ka = _ka(calls)
    ka._on_samples(_batch(1000, (100, 100)),
                   _q(3_000, 0, [_gap(GapSource.NETWORK_LOSS, 100, 100),
                                 _gap(GapSource.NETWORK_LOSS, 600, 100)]))
    assert calls == [("lost", 3_000, 1000, (100, 100))]


def test_kastream_unreported_zero_run_is_never_shipped_clean():
    calls = []
    ka = _ka(calls)
    ka._on_samples(_batch(600, (200, 150)), _q(7_000, 0))
    assert calls == [("pkt", 7_000, 200), ("lost", 7_200, 150, (150,)),
                     ("pkt", 7_350, 250)]


def test_kastream_short_zero_runs_are_signal():
    calls = []
    ka = _ka(calls)
    ka._on_samples(_batch(600, (200, 10)), _q(7_000, 0))
    assert calls == [("pkt", 7_000, 600)]


def test_kastream_empty_payload_condemns_nothing():
    calls = []
    ka = _ka(calls)
    ka._on_samples(_batch(640),
                   _q(1_000, 0, [_gap(GapSource.EMPTY_PAYLOAD, 100, 320)]))
    assert calls == [("pkt", 1_000, 640)]


def test_kastream_stream_interruption_condemns_nothing():
    # ka9q-python reports a jump too long to fill as STREAM_INTERRUPTION,
    # duration 0, and starts a new batch after it: no zeros to find.
    calls = []
    ka = _ka(calls)
    ka._on_samples(_batch(640),
                   _q(1_000, 0, [_gap(GapSource.STREAM_INTERRUPTION, 640, 0)]))
    assert calls == [("pkt", 1_000, 640)]


def test_kastream_missing_rtp_start_is_loud_and_never_synthesised(caplog):
    caplog.set_level(logging.ERROR)
    calls = []
    ka = _ka(calls)
    ka._on_samples(_batch(100), _q(None, 0))       # nowhere to place it
    assert calls == [] and "no delivered_rtp_start" in caplog.text
    ka._on_samples(_batch(100), _q(2_000, 0))
    ka._on_samples(_batch(100), _q(None, 100))
    assert calls == [("pkt", 2_000, 100), ("lost", 2_100, 100, (100,))]


def test_kastream_with_the_real_resequencer_ships_no_hole():
    """Drive ka9q-python's own resequencer through two lost packets (the
    reviewer's double-count case) and feed each emitted chunk, with the
    quality it would carry, to the adapter."""
    from ka9q.resequencer import PacketResequencer, RTPPacket
    per = 100
    rs = PacketResequencer(buffer_size=8, samples_per_packet=per, sample_rate=16_000)
    calls, delivered = [], 0
    ka = _ka(calls)
    ka._min_zero_run = per
    lost_seq = {10, 40}
    for seq in range(80):
        if seq in lost_seq:
            continue
        sig = (np.ones(per) * (1 + seq) + 1j).astype(np.complex64)
        out, gaps = rs.process_packet(RTPPacket(seq, seq * per, 1, sig))
        if out is not None and len(out):
            ka._on_samples(out, _q(rs.last_chunk_rtp_start, delivered, gaps))
            delivered += len(out)
    pkts = [c for c in calls if c[0] == "pkt"]
    lost = [c for c in calls if c[0] == "lost"]
    assert [c[1] for c in lost] == [10 * per, 40 * per] and all(c[2] == per for c in lost)
    # every shipped piece is signal: its samples cover everything but the holes
    assert sum(c[2] for c in pkts) == delivered - 2 * per
    assert sum(c[2] for c in calls) == delivered


def test_changed_ssrc_on_re_ensure_stops_the_source(fake_radiod, caplog):
    caplog.set_level(logging.ERROR)
    src = fake_radiod(rate=64_000, interval_s=1.0, restart_at_rtp=200_000)
    orig = src.fake._ensure

    def changing(**kw):
        info = orig(**kw)
        if len(src.fake.ensure_calls) > 1:
            info.ssrc = 0x9999
        return info
    src.fake.control.ensure_channel = changing
    with pytest.raises(RuntimeError, match="changed ssrc"):
        src.take_all()
    assert "returned ssrc" in caplog.text


def _reseq_run(sizes, lost, zero_pkts, drop_sources=()):
    """ka9q-python's real resequencer (180-sample fragments), batched ten
    chunks at a time as RadiodStream does, into the adapter.  Returns the
    adapter's calls plus the shipped pieces that hold exact zeros.
    ``drop_sources`` names gap sources whose reports are withheld, as an
    older ka9q-python withheld radiod's block-drop report."""
    from ka9q.resequencer import PacketResequencer, RTPPacket

    class FS:
        def __init__(self, channel, on_samples):
            pass

    calls = []
    from chirp_recorder.core.source import _KaStream
    ka = _KaStream(None,
                   lambda r, s: calls.append(("pkt", r, len(s), bool((np.asarray(s) == 0).any()))),
                   lambda r, n, g: calls.append(("lost", r, n)), _stream_cls=FS)
    rs = PacketResequencer(buffer_size=8, samples_per_packet=180, sample_rate=64_000)
    ts, sb, gb, start, cnt, delivered = 0, [], [], None, 0, 0
    for seq, n in enumerate(sizes):
        t, ts = ts, ts + n
        if seq in lost:
            continue
        sig = (np.zeros(n, np.complex64) if seq in zero_pkts
               else (np.ones(n) * (1 + seq) + 1j).astype(np.complex64))
        out, gaps = rs.process_packet(RTPPacket(seq, t, 1, sig))
        if out is not None:
            if not sb:
                start = rs.last_chunk_rtp_start
            sb.append(out)
            gb.extend(g for g in gaps
                      if getattr(g.source, "value", g.source) not in drop_sources)
            cnt += 1
            if cnt >= 10:
                s = np.concatenate(sb)
                ka._on_samples(s, SimpleNamespace(delivered_rtp_start=start,
                                                  batch_start_sample=delivered,
                                                  batch_gaps=gb))
                delivered += len(s)
                sb, gb, cnt = [], [], 0
    return calls


# 64 kS/s, 20 ms packet = 7 fragments of 180 plus a 20-sample tail
_SIZES = ([180] * 7 + [20]) * 20


def test_short_tail_fragment_lost_alone_is_never_shipped_clean():
    calls = _reseq_run(_SIZES, {15}, set())
    assert not [c for c in calls if c[0] == "pkt" and c[3]]
    assert any(c[0] == "lost" for c in calls)


def test_short_reported_gap_beside_an_unreported_long_run_condemns_the_batch(caplog):
    caplog.set_level(logging.ERROR)
    # fragment 15 (20 samples) lost; a radiod zero-block fragment 17 arrives while
    # the resequencer waits, and that report goes missing (ka9q-python dropped
    # it until it learned to report radiod_block_drop; withheld here so the
    # condemn path stays covered)
    calls = _reseq_run(_SIZES, {15}, {17}, drop_sources={"radiod_block_drop"})
    assert not [c for c in calls if c[0] == "pkt" and c[3]], calls
    assert "do not match one to one" in caplog.text


def test_kastream_short_report_matches_its_own_short_run():
    calls = []
    ka = _ka(calls)
    ka._on_samples(_batch(500, (200, 20)),
                   _q(4_000, 0, [_gap(GapSource.NETWORK_LOSS, 200, 20)]))
    assert calls == [("pkt", 4_000, 200), ("lost", 4_200, 20, (20,)),
                     ("pkt", 4_220, 280)]


def test_kastream_run_shorter_than_its_report_condemns_the_batch():
    calls = []
    ka = _ka(calls)
    ka._on_samples(_batch(500, (200, 30)),
                   _q(4_000, 0, [_gap(GapSource.NETWORK_LOSS, 200, 100)]))
    assert calls == [("lost", 4_000, 500, (100,))]


# --- counter-map breaks: radiod loses time while RTP runs on -----------------
# 64 kS/s from 129.6 MS/s: 64 output samples and 129 600 input samples per
# block, 2025 input samples per output sample.  A skip of 160 blocks is 160 ms.

SKIP_IN = 160 * 129_600


def _old_map(rtp):
    return 1_000_000_000 + rtp * 2025


def test_contradicting_poll_is_a_break_refit_and_straddler_dropped(fake_radiod, caplog):
    caplog.set_level(logging.WARNING)
    src = fake_radiod(rate=64_000, interval_s=1.0, skip_at_rtp=300_000, skip_blocks=160)
    got = {i.first_rtp: i for i in src.take_all()}
    # before the break: the old map; across it: dropped; after it: the new map
    for f in (0, 64_000, 128_000, 192_000):
        assert got[f].first_input_index == _old_map(f)
    assert 256_000 not in got
    for f in (320_000, 384_000):
        assert got[f].first_input_index == _old_map(f) + SKIP_IN
        assert s32(f - got[f].status_pair.rtp_timesnap) >= 0
        assert got[f].status_pair.rtp_timesnap >= 300_000      # a pair from after it
    assert len({i.input_epoch_gps_s for i in got.values()}) == 1
    st = src.stats
    assert st["breaks"] == 1 and st["break_dropped"] == 1 and st["outlier_polls"] == 0
    msgs = [r.getMessage() for r in caplog.records]
    assert sum("broke" in m for m in msgs) == 1                # one line per break
    assert not any("contradicts" in m for m in msgs)           # none per poll
    assert any("+20736000 input samples (+160.000 ms)" in m for m in msgs)


def test_lone_contradicting_poll_changes_nothing(fake_radiod):
    # a single poll a block off, the rest agree: no break, nothing dropped
    src = fake_radiod(rate=64_000, interval_s=1.0, torn_poll_at_rtp=300_000)
    got = src.take_all()
    assert [i.first_rtp for i in got][:7] == [k * 64_000 for k in range(7)]
    for i in got:
        assert i.first_input_index == _old_map(i.first_rtp)
    st = src.stats
    assert st["breaks"] == 0 and st["break_dropped"] == 0 and st["outlier_polls"] == 1


def test_half_sample_rounding_is_no_break(fake_radiod):
    # 128 kS/s: the map lands on half input samples, within tolerance
    src = fake_radiod(rate=128_000, interval_s=0.5)
    got = src.take_all()
    assert len(got) >= 10
    assert src.stats["breaks"] == 0 and src.stats["outlier_polls"] == 0


def test_interval_waits_for_a_poll_past_its_end(fake_radiod):
    # the last interval of the recording has no poll after it: never labelled
    src = fake_radiod(rate=64_000, interval_s=1.0)
    got = src.take_all()
    assert [i.first_rtp for i in got] == [k * 64_000 for k in range(7)]   # not 448 000


def test_stream_break_with_contiguous_rtp_refits_and_drops_its_interval(fake_radiod, caplog):
    caplog.set_level(logging.ERROR)
    src = fake_radiod(rate=64_000, interval_s=1.0, break_at_rtp=300_800)
    got = {i.first_rtp: i for i in src.take_all()}
    assert 256_000 not in got
    assert {0, 64_000, 128_000, 192_000, 320_000, 384_000} <= set(got)
    for f, iv in got.items():
        assert iv.first_input_index == _old_map(f)
    assert src.stats["stream_breaks"] == 1 and src.stats["discarded"] >= 1
    assert "stream break" in caplog.text


def _ka_breaks(calls):
    from chirp_recorder.core.source import _KaStream
    return _KaStream(None, lambda r, s: calls.append(("pkt", r, len(s))),
                     lambda r, n, d: calls.append(("lost", r, n, tuple(d))),
                     on_break=lambda r, why: calls.append(("break", r, why)),
                     _stream_cls=_Cls)


def test_kastream_reports_epoch_start_as_a_break():
    calls = []
    ka = _ka_breaks(calls)
    q = _q(1_000, 0)
    q.epoch_start, q.epoch_reason = True, "gap_too_long"
    ka._on_samples(_batch(640), q)
    assert calls == [("break", 1_000, "gap_too_long"), ("pkt", 1_000, 640)]
    calls.clear()
    ka._on_samples(_batch(640), _q(1_640, 640))                # an ordinary batch
    assert calls == [("pkt", 1_640, 640)]


def test_kastream_reports_stream_interruption_as_a_break():
    calls = []
    ka = _ka_breaks(calls)
    ka._on_samples(_batch(640),
                   _q(1_000, 0, [_gap(GapSource.STREAM_INTERRUPTION, 0, 0)]))
    assert calls[0][:2] == ("break", 1_000) and calls[1] == ("pkt", 1_000, 640)


def test_stream_start_epoch_is_no_break(fake_radiod, caplog):
    # ka9q-python marks the first delivery of every stream epoch_start=True,
    # epoch_reason "start": no break, no ERROR, generation 0 keeps its map
    from chirp_recorder.core.source import _KaStream
    caplog.set_level(logging.ERROR)
    src = fake_radiod(rate=64_000, interval_s=1.0).source
    ka = _KaStream(None, src._on_packet, src._on_lost, on_break=src._on_break,
                   _stream_cls=_Cls)
    q = _q(0, 0)
    q.epoch_start, q.epoch_reason = True, "start"
    ka._on_samples(_batch(640), q)
    q2 = _q(640, 640)
    q2.epoch_start, q2.epoch_reason = False, None
    ka._on_samples(_batch(640), q2)
    assert src._gen == 0 and src.stats["stream_breaks"] == 0
    assert src.stats["discarded"] == 0 and caplog.records == []
    assert src._filled == 1280


def test_pair_never_comes_from_before_a_skip(fake_radiod):
    # generation 1 opens after a gap (segment start None) on a map stepped by
    # a skip; a nearer run poll from before the skip must not be its pair
    import collections
    from chirp_recorder.core.source import _Segment
    from hamsci_dsp.counter_map import CounterMap, CounterPoll
    src = fake_radiod(rate=64_000, interval_s=1.0).source

    def poll(rtp, skipped):
        inp = _old_map(rtp) + (SKIP_IN if skipped else 0)
        return CounterPoll(rtp_timesnap=rtp, input_samples=inp, filter_blocksize=129_600,
                           input_samprate=IN, output_samprate=64_000,
                           gps_time_ns=10**18 + rtp)
    new = [poll(r, True) for r in (300_800, 307_200, 313_600)]
    m = CounterMap.from_polls(new, min_agree=3)
    seg = _Segment(start=None, map=m, run=0, confirmed=313_600)
    src._run_polls[0] = collections.deque([*new, poll(318_400, False)])  # before the skip
    pair = src._pair_for(0, 320_000, seg)
    assert pair.rtp_timesnap == 313_600


def test_a_reported_radiod_block_drop_beside_a_short_gap_is_two_losses(caplog):
    """Today's ka9q-python reports the radiod block drop, so both reports
    match their own zero runs: nothing condemned, nothing shipped as signal."""
    caplog.set_level(logging.ERROR)
    calls = _reseq_run(_SIZES, {15}, {17})
    assert not [c for c in calls if c[0] == "pkt" and c[3]], calls
    assert sorted(c[2] for c in calls if c[0] == "lost") == [20, 180]
    assert "do not match one to one" not in caplog.text
