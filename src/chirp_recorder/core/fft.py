"""Complex FFTs for the detector: libfftw3f in single precision, numpy as the fallback.

``fft(x, axis)`` and ``ifft(x, axis)`` take 1-D or 2-D input along any axis.
On the FFTW path they cast the input to complex64, run one cached FFTW plan,
and return complex64; ``ifft`` scales by 1/n, as numpy does.  On a CODAR
interval single precision changes no arrival (tests/test_fft_detect.py).

Plans come from FFTW_ESTIMATE, cached by (n, howmany, stride, dist,
direction, input alignment, output alignment).  The FFTW planner is not
thread-safe, so one lock covers plan creation; execution uses the new-array
call ``fftwf_execute_dft``, which FFTW allows from any thread.  ctypes drops
the GIL for the call, so threads run their transforms in parallel.

The numpy path runs when libfftw3f.so.3 cannot be loaded, for a layout this
module does not plan (more than two dimensions, an empty axis), and when the
environment sets ``CHIRP_FFT=numpy``.  Each reason logs once.  ``using()``
picks the backend for the current thread (tests and benchmarks).
"""
from __future__ import annotations

import contextlib
import ctypes
import logging
import os
import threading
from collections import Counter

import numpy as np

log = logging.getLogger(__name__)

_LIB_NAMES = ("libfftw3f.so.3", "libfftw3f.so")
FFTW_FORWARD = -1
FFTW_BACKWARD = 1
FFTW_ESTIMATE = 1 << 6

_lib = None
_lib_tried = False
_warned: set = set()
_plans: dict = {}
_plan_lock = threading.Lock()      # the FFTW planner is not thread-safe
_local = threading.local()
_counts: Counter = Counter()       # (direction, shape, axis) -> calls, both backends


def _warn_once(key: str, msg: str, *args) -> None:
    if key not in _warned:
        _warned.add(key)
        log.warning(msg, *args)


def _load():
    """The libfftw3f handle, or None (logged once)."""
    global _lib, _lib_tried
    if _lib_tried:
        return _lib
    with _plan_lock:
        if _lib_tried:
            return _lib
        lib = None
        for name in _LIB_NAMES:
            try:
                lib = ctypes.CDLL(name)
                break
            except OSError:
                continue
        if lib is not None:
            lib.fftwf_plan_many_dft.restype = ctypes.c_void_p
            lib.fftwf_plan_many_dft.argtypes = [
                ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_uint]
            lib.fftwf_execute_dft.restype = None
            lib.fftwf_execute_dft.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
            lib.fftwf_alignment_of.restype = ctypes.c_int
            lib.fftwf_alignment_of.argtypes = [ctypes.c_void_p]
        _lib, _lib_tried = lib, True
    if lib is None:
        _warn_once("nolib", "libfftw3f.so.3 not found (Debian package libfftw3-single3); "
                   "chirp-recorder runs its FFTs in numpy, about 3x slower")
    return lib


def fftw_available() -> bool:
    return _load() is not None


def _choose_backend() -> str:
    """The process default: CHIRP_FFT=numpy forces numpy; otherwise FFTW when it loads."""
    want = os.environ.get("CHIRP_FFT", "").strip().lower()
    if want == "numpy":
        return "numpy"
    if want not in ("", "fftw", "auto"):
        _warn_once("env:" + want, "CHIRP_FFT=%s not understood; using the default", want)
    return "fftw" if _load() is not None else "numpy"


def backend() -> str:
    """The backend this thread uses: "fftw" or "numpy"."""
    b = getattr(_local, "backend", None)
    return b if b is not None else _choose_backend()


@contextlib.contextmanager
def using(name):
    """Run this thread's FFTs on ``name`` ("fftw", "numpy", or None for the default)."""
    if name not in (None, "fftw", "numpy"):
        raise ValueError(f"unknown FFT backend {name!r}")
    if name == "fftw" and not fftw_available():
        raise RuntimeError("libfftw3f is not loadable")
    old = getattr(_local, "backend", None)
    _local.backend = name
    try:
        yield
    finally:
        _local.backend = old


def plan_count() -> int:
    return len(_plans)


def clear_plans() -> None:
    """Forget cached plans (tests).  FFTW plans are not freed: a plan another
    thread still executes must stay valid, and a few dozen plans cost little."""
    with _plan_lock:
        _plans.clear()


def counts() -> Counter:
    return _counts


def _scratch(nbytes: int, align: int) -> np.ndarray:
    """A byte buffer whose start has the same address mod 64 as ``align``."""
    buf = np.empty(nbytes + 64, np.uint8)
    off = (align - buf.ctypes.data) % 64
    return buf[off:off + nbytes]


def _plan(lib, n, howmany, stride, dist, sign, ptr_in, ptr_out):
    al_in, al_out = lib.fftwf_alignment_of(ptr_in), lib.fftwf_alignment_of(ptr_out)
    key = (n, howmany, stride, dist, sign, al_in, al_out)
    p = _plans.get(key)
    if p is not None:
        return p
    with _plan_lock:
        p = _plans.get(key)
        if p is None:
            nbytes = 8 * n * howmany
            # Scratch arrays with the caller's alignment: a plan may only run on
            # new arrays whose fftwf_alignment_of equals the planned ones.
            si, so = _scratch(nbytes, ptr_in % 64), _scratch(nbytes, ptr_out % 64)
            nn = (ctypes.c_int * 1)(n)
            p = lib.fftwf_plan_many_dft(1, nn, howmany, si.ctypes.data, None, stride, dist,
                                        so.ctypes.data, None, stride, dist, sign, FFTW_ESTIMATE)
            if p:
                _plans[key] = p
    return p


def _fftw(x: np.ndarray, axis: int, sign: int):
    """The FFTW transform, or None when this layout goes to numpy."""
    lib = _load()
    if lib is None:
        return None
    if x.ndim not in (1, 2) or x.size == 0:
        _warn_once(f"layout:{x.ndim}", "FFT of a %d-D or empty array: numpy runs it", x.ndim)
        return None
    ax = axis % x.ndim
    a = np.ascontiguousarray(x, dtype=np.complex64)
    if a.ndim == 1:
        n, howmany, stride, dist = a.shape[0], 1, 1, a.shape[0]
    elif ax == 1:
        n, howmany, stride, dist = a.shape[1], a.shape[0], 1, a.shape[1]
    else:
        n, howmany, stride, dist = a.shape[0], a.shape[1], a.shape[1], 1
    out = np.empty_like(a)
    p = _plan(lib, n, howmany, stride, dist, sign, a.ctypes.data, out.ctypes.data)
    if not p:
        _warn_once("plan", "FFTW gave no plan for n=%d x %d: numpy runs it", n, howmany)
        return None
    lib.fftwf_execute_dft(p, a.ctypes.data, out.ctypes.data)
    if sign == FFTW_BACKWARD:
        out *= np.float32(1.0 / n)
    return out


def fft(x, axis: int = -1) -> np.ndarray:
    """Forward FFT along ``axis`` (numpy's sign and scaling)."""
    x = np.asarray(x)
    _counts[("fft", x.shape, axis % max(x.ndim, 1))] += 1
    if backend() == "fftw":
        r = _fftw(x, axis, FFTW_FORWARD)
        if r is not None:
            return r
    return np.fft.fft(x, axis=axis)


def ifft(x, axis: int = -1) -> np.ndarray:
    """Inverse FFT along ``axis``, scaled by 1/n as numpy's."""
    x = np.asarray(x)
    _counts[("ifft", x.shape, axis % max(x.ndim, 1))] += 1
    if backend() == "fftw":
        r = _fftw(x, axis, FFTW_BACKWARD)
        if r is not None:
            return r
    return np.fft.ifft(x, axis=axis)
