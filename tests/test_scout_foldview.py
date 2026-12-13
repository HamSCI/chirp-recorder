"""The fine view's fold bookkeeping: pendings, shadows, duplicates."""
from hamsci_dsp.chirp.fold import Family, FoldPeak
from hamsci_dsp.chirp.streaks import Streak

from chirp_recorder.scout.foldview import (PENDING_MAX_AGE_S, Pending, drop_shadows,
                                           duplicates_fold)

AGL = Family(-25733.9, 1.0, 25734.0, "-25734@1")
NEIGH = Family(-22057.6, 0.5, 22058.0, "-22058@0.5")


def peak(fam=AGL, freq=4.4634e6, sigma=40.0):
    return FoldPeak(fam, 0, freq, sigma, 5.0, {}, 150.0)


def test_pending_confirms_within_ten_bins_and_is_replaced():
    p = Pending()
    assert p.visit([peak()], lo_hz=4e6, hi_hz=5e6, tol_hz=1500.0, now=0.0) == [False]
    assert p.visit([peak(freq=4.4634e6 + 1500)], lo_hz=4e6, hi_hz=5e6,
                   tol_hz=1500.0, now=10.0) == [True]
    assert list(p) == [("-25734@1", 4.4634e6 + 1500)]
    assert p.visit([], lo_hz=4e6, hi_hz=5e6, tol_hz=1500.0, now=20.0) == []
    assert len(p) == 0                      # unconfirmed at its next visit: gone


def test_pending_outside_the_dwell_waits_then_ages_out():
    p = Pending()
    p.visit([peak()], lo_hz=4e6, hi_hz=5e6, tol_hz=1500.0, now=0.0)
    p.visit([], lo_hz=9e6, hi_hz=10e6, tol_hz=1500.0, now=100.0)
    assert len(p) == 1
    p.visit([], lo_hz=9e6, hi_hz=10e6, tol_hz=1500.0, now=PENDING_MAX_AGE_S + 1)
    assert len(p) == 0


def test_shadow_of_a_strong_sweep_drops_but_a_strong_neighbour_stays():
    kept, n = drop_shadows([peak(), peak(NEIGH, 4.4520e6, 0.5 * 40.0)])
    assert [k.family.key for k in kept] == ["-25734@1"] and n == 1
    kept, n = drop_shadows([peak(), peak(NEIGH, 4.4520e6, 0.8 * 40.0)])
    assert n == 0
    kept, n = drop_shadows([peak(), peak(NEIGH, 4.60e6, 10.0)])     # far away
    assert n == 0


def test_streak_duplicates_a_fold_peak_anywhere_on_its_band():
    s = Streak(4.4505e6, 25734.0, -25700.0, 1.0, None, 30.0, 10, 0.9, False, ())
    assert duplicates_fold(s, [peak(freq=4.4634e6)], 1500.0)          # band top
    assert not duplicates_fold(s, [peak(freq=4.49e6)], 1500.0)
    up = Family(25733.9, 1.0, 25734.0, "25734@1")
    assert not duplicates_fold(s, [peak(up, 4.4634e6)], 1500.0)       # other sign
    fast = Family(-49629.7, 1.0, 51468.0, "-49630@1")
    assert not duplicates_fold(s, [peak(fast, 4.4634e6)], 1500.0)     # rate 93 % off


def test_a_repeat_may_come_from_the_neighbouring_family():
    """R14: -22058 and -25734 Hz/s fold alike at 0.15 s frames; the key may flip."""
    n1 = Family(-22057.6, 1.0, 22058.0, "-22058@1")
    p = Pending()
    p.visit([peak(n1)], lo_hz=4e6, hi_hz=5e6, tol_hz=1500.0, now=0.0)
    assert p.visit([peak()], lo_hz=4e6, hi_hz=5e6, tol_hz=1500.0, now=10.0) == [True]
    far = Family(-49629.7, 1.0, 51468.0, "-49630@1")              # 93 % off
    half = Family(-25733.9, 0.5, 25734.0, "-25734@0.5")            # other period
    up = Family(25733.9, 1.0, 25734.0, "25734@1")                  # other sign
    for f in (far, half, up):
        assert p.visit([peak(f)], lo_hz=4e6, hi_hz=5e6, tol_hz=1500.0, now=20.0) == [False]
        p.visit([peak()], lo_hz=4e6, hi_hz=5e6, tol_hz=1500.0, now=21.0)


def test_streak_duplicates_a_peak_of_the_neighbouring_rate():
    s = Streak(4.4505e6, 25734.0, -25700.0, 1.0, None, 30.0, 10, 0.9, False, ())
    n1 = Family(-22057.6, 1.0, 22058.0, "-22058@1")
    assert duplicates_fold(s, [peak(n1, 4.4634e6)], 1500.0)


def test_a_pending_inside_another_windows_edge_margin_survives_it():
    """Window A (4-6 MHz) nominates at 5.99 MHz.  Window B (5.98-7.98 MHz)
    holds it 10 kHz inside its edge, within AGL1's 25.7 kHz sweep span, where
    B's fold drops peaks: B's visit must not delete it, and A's next visit
    confirms it."""
    p = Pending()
    p.visit([peak(freq=5.99e6)], lo_hz=4e6, hi_hz=6.2e6, tol_hz=1500.0, now=0.0)
    p.visit([], lo_hz=5.98e6, hi_hz=7.98e6, tol_hz=1500.0, now=10.0)
    assert list(p) == [("-25734@1", 5.99e6)]
    assert p.visit([peak(freq=5.99e6)], lo_hz=4e6, hi_hz=6.2e6, tol_hz=1500.0,
                   now=20.0) == [True]


def test_one_pending_confirms_one_peak_and_one_source_one_row():
    n1 = Family(-22057.6, 1.0, 22058.0, "-22058@1")
    # One pending, two matching peaks: only the stronger confirms.
    p = Pending()
    p.visit([peak()], lo_hz=4e6, hi_hz=5e6, tol_hz=1500.0, now=0.0)
    assert p.visit([peak(sigma=30.0), peak(n1, 4.4634e6 + 900, sigma=35.0)],
                   lo_hz=4e6, hi_hz=5e6, tol_hz=1500.0, now=10.0) == [False, True]
    # Two pendings 45 bins apart, both families again: one sweep, one row.
    p = Pending()
    a, b = peak(freq=4.4634e6, sigma=40.0), peak(n1, 4.4634e6 + 45 * 150, sigma=38.0)
    p.visit([a, b], lo_hz=4e6, hi_hz=5e6, tol_hz=1500.0, now=0.0)
    assert p.visit([a, b], lo_hz=4e6, hi_hz=5e6, tol_hz=1500.0, now=10.0) == [True, False]
    assert len(p) == 2                       # both stay pending for the next visit
    # A far-away sweep of the neighbouring family is another source.
    p = Pending()
    c = peak(n1, 4.70e6, sigma=38.0)
    p.visit([a, c], lo_hz=4e6, hi_hz=5e6, tol_hz=1500.0, now=0.0)
    assert p.visit([a, c], lo_hz=4e6, hi_hz=5e6, tol_hz=1500.0, now=10.0) == [True, True]


def test_a_peak_one_frame_of_smear_past_the_band_is_still_a_duplicate():
    # Each frame lights every bin the sweep crossed in it (~0.15 s x 25.7 kHz/s
    # = 3.9 kHz), so a fold peak can stand up to one frame's sweep past the
    # streak's band (4.6627 MHz against a band top of 4.6599 MHz): same source.
    s = Streak(4646925.0, 25734.0, -25700.0, 1.0, None, 30.0, 10, 0.9, False, ())
    assert duplicates_fold(s, [peak(freq=4662675.0)], 1500.0, frame_s=0.15)
    assert not duplicates_fold(s, [peak(freq=4662675.0)], 1500.0)          # no frame given
    assert not duplicates_fold(s, [peak(freq=4672000.0)], 1500.0, frame_s=0.15)  # beyond
