"""chirp_recorder.core.fft: libfftw3f through ctypes, numpy as the fallback."""
import logging
import threading

import numpy as np
import pytest

from chirp_recorder.core import fft as F


def _data(shape, seed=1):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)


needs_fftw = pytest.mark.skipif(not F.fftw_available(), reason="libfftw3f.so.3 not loadable")


@needs_fftw
@pytest.mark.parametrize("shape,axis", [((1000,), -1), ((1000,), 0), ((7, 960), 1), ((7, 960), -1),
                                        ((30, 128), 0), ((5, 64), 0), ((3, 128_000), 1)])
def test_fftw_matches_numpy(shape, axis):
    x = _data(shape)
    with F.using("fftw"):
        got_f, got_i = F.fft(x, axis=axis), F.ifft(x, axis=axis)
        assert F.backend() == "fftw"
    want_f = np.fft.fft(x.astype(np.complex128), axis=axis)
    want_i = np.fft.ifft(x.astype(np.complex128), axis=axis)
    assert got_f.dtype == np.complex64 and got_f.shape == shape
    # single precision: errors near 1e-7 of the transform's own scale
    assert np.max(np.abs(got_f - want_f)) < 1e-5 * np.max(np.abs(want_f))
    assert np.max(np.abs(got_i - want_i)) < 1e-5 * np.max(np.abs(want_i))   # 1/n, as numpy


@needs_fftw
def test_fftw_takes_complex128_views_and_leaves_input_alone():
    base = _data((9, 400)).astype(np.complex128)
    x = base[::2, 1:301]                               # strided, not contiguous
    keep = x.copy()
    with F.using("fftw"):
        got = F.fft(x, axis=1)
    assert np.array_equal(x, keep)
    assert np.allclose(got, np.fft.fft(keep, axis=1), rtol=0, atol=1e-4 * np.abs(got).max())


@needs_fftw
def test_fftw_misaligned_input_matches():
    buf = _data((4 * 512 + 1,))
    x = buf[1:].reshape(4, 512)                         # 8-byte offset from numpy's own alignment
    with F.using("fftw"):
        a = F.fft(x, axis=1)
        b = F.fft(np.ascontiguousarray(x), axis=1)
    assert np.allclose(a, b, atol=1e-6 * np.abs(b).max())


def test_numpy_backend_is_plain_numpy():
    x = _data((6, 256)).astype(np.complex128)
    with F.using("numpy"):
        assert F.backend() == "numpy"
        assert np.array_equal(F.fft(x, axis=1), np.fft.fft(x, axis=1))
        assert np.array_equal(F.ifft(x, axis=0), np.fft.ifft(x, axis=0))


def test_env_switch_forces_numpy(monkeypatch):
    monkeypatch.setenv("CHIRP_FFT", "numpy")
    assert F._choose_backend() == "numpy"
    monkeypatch.setenv("CHIRP_FFT", "")
    assert F._choose_backend() == ("fftw" if F.fftw_available() else "numpy")


def test_missing_library_falls_back_and_logs_once(monkeypatch, caplog):
    monkeypatch.setattr(F, "_LIB_NAMES", ("libdefinitely-not-fftw.so.9",))
    monkeypatch.setattr(F, "_lib", None)
    monkeypatch.setattr(F, "_lib_tried", False)
    monkeypatch.setattr(F, "_warned", set())
    monkeypatch.delenv("CHIRP_FFT", raising=False)
    x = _data((4, 128)).astype(np.complex128)
    with caplog.at_level(logging.WARNING, logger="chirp_recorder.core.fft"):
        assert F._choose_backend() == "numpy"
        with F.using(None):
            for _ in range(3):
                assert np.array_equal(F.fft(x, axis=1), np.fft.fft(x, axis=1))
    msgs = [r for r in caplog.records if "libfftw3f" in r.getMessage()]
    assert len(msgs) == 1


@needs_fftw
def test_unsupported_layout_falls_back_and_logs_once(monkeypatch, caplog):
    monkeypatch.setattr(F, "_warned", set())
    x = _data((3, 4, 32))
    with caplog.at_level(logging.WARNING, logger="chirp_recorder.core.fft"), F.using("fftw"):
        for _ in range(3):
            got = F.fft(x, axis=1)
    assert np.allclose(got, np.fft.fft(x, axis=1))
    assert len([r for r in caplog.records if "numpy" in r.getMessage()]) == 1
    with F.using("fftw"):                                # empty and n=1 go to numpy, no crash
        assert F.fft(np.zeros((0, 8), np.complex64), axis=1).shape == (0, 8)


@needs_fftw
def test_plan_cache_is_thread_safe():
    F.clear_plans()
    shapes = [(m, n) for m in (1, 3, 8) for n in (96, 250, 1024, 3000)]
    data = {s: _data(s, seed=s[0] * 7 + s[1]) for s in shapes}
    want = {s: np.fft.fft(data[s].astype(np.complex128), axis=1) for s in shapes}
    errors = []
    barrier = threading.Barrier(8)

    def work(k):
        try:
            barrier.wait()
            with F.using("fftw"):
                for rep in range(20):
                    s = shapes[(k + rep) % len(shapes)]
                    got = F.fft(data[s], axis=1)
                    if np.max(np.abs(got - want[s])) > 1e-5 * np.max(np.abs(want[s])):
                        errors.append((k, s))
                    back = F.ifft(got, axis=1)
                    if np.max(np.abs(back - data[s])) > 1e-5 * np.max(np.abs(data[s])):
                        errors.append((k, s, "inv"))
        except Exception as exc:          # noqa: BLE001 - surface it in the assert
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(k,)) for k in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    # one plan per (shape, axis, direction, alignment); 8 threads made no duplicates
    assert F.plan_count() <= 2 * len(shapes) * 2


def test_using_is_per_thread():
    seen = {}

    def other():
        seen["b"] = F.backend()

    with F.using("numpy"):
        t = threading.Thread(target=other)
        t.start()
        t.join()
        assert F.backend() == "numpy"
    assert seen["b"] == F._choose_backend()
