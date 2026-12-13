from chirp_recorder.core.catalogue import load_seed
from chirp_recorder.scout.families import seed_band, seed_families


def test_seed_families_count():
    codar = [t for t in load_seed().values() if t.kind == "codar"]
    pairs = {(round(t.rate_hz_per_s, 1), round(t.period_s, 4)) for t in codar}
    assert len(pairs) == 26
    fams = seed_families()
    assert len(fams) == 18
    assert {f.period_s for f in fams} <= {0.25, 0.5, 1.0}


def test_seed_band_finds_agl1():
    fams = seed_families()
    f = next(f for f in fams if f.key == "-25734@1")
    assert seed_band(f, 4.4506e6) == 4450500 - 12867
    assert seed_band(f, 9.0e6) is None
