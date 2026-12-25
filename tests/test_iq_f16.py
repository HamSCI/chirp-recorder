"""CHIRP_IQ_ENCODING=f16: half the radiod multicast, the same samples downstream.

radiod's F16 output is a plain cast.  At gain 0 the chirp channels sit far below
float16's normal range (hf-timestd measured RMS -73 to -112 dB re 1.0 on the same
radiods; docs/superpowers/specs/2026-11-11-f16-archive-design.md there), where a
plain cast keeps only 43-73 dB of signal-to-rounding.  So with F16 the channel is
asked for +72.25 dB of gain (x4096, the scale hf-timestd's F16 archive uses: 73.5 dB
on every channel) and each packet is divided by 4096 on arrival.
"""
import numpy as np
import pytest

from chirp_recorder.core import source as source_mod


def test_default_is_f32_at_unit_gain():
    w = source_mod.iq_wire_from_env({})
    assert (w.encoding, w.gain_db, w.scale) == (4, 0.0, 1.0)


@pytest.mark.parametrize("val", ["f16", "F16", " f16 ", "f16le"])
def test_f16_asks_for_gain_and_undoes_it(val):
    w = source_mod.iq_wire_from_env({"CHIRP_IQ_ENCODING": val})
    assert w.encoding == 6
    assert w.gain_db == pytest.approx(20 * np.log10(4096))
    assert w.scale == 1 / 4096


def test_unknown_value_falls_back_to_f32(caplog):
    w = source_mod.iq_wire_from_env({"CHIRP_IQ_ENCODING": "s16"})
    assert w.encoding == 4 and w.scale == 1.0
    assert "CHIRP_IQ_ENCODING" in caplog.text


def test_channel_request_carries_f16_and_the_gain(fake_radiod, monkeypatch):
    monkeypatch.setenv("CHIRP_IQ_ENCODING", "f16")
    src = fake_radiod(rate=64_000, interval_s=1.0)
    src.take(1)
    kw = src.fake.ensure_calls[0]
    assert kw["encoding"] == 6
    assert kw["gain"] == pytest.approx(72.2472, abs=1e-3)
    assert kw["agc_enable"] == 0


def test_f16_packets_are_scaled_back(fake_radiod, monkeypatch):
    # The fake radiod delivers its usual samples; with F16 asked for, radiod would
    # have multiplied them by 4096, so the source must hand on samples / 4096.
    base = fake_radiod(rate=64_000, interval_s=1.0).take(1)[0].samples
    monkeypatch.setenv("CHIRP_IQ_ENCODING", "f16")
    got = fake_radiod(rate=64_000, interval_s=1.0).take(1)[0].samples
    assert got.dtype == np.complex64
    np.testing.assert_allclose(got, base / 4096, rtol=1e-6, atol=0)
