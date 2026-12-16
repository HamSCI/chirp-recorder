"""`chirp-recorder agree`: the verdict sigmond's `chirp check` stores."""
import json
from types import SimpleNamespace

import pytest

# contract binds load_instance when first imported: import it before the
# fixture swaps that name, or it keeps the stand-in for the whole session.
from chirp_recorder import cli, contract  # noqa: F401
from test_agree import SINCE, UNTIL, station


@pytest.fixture
def run(tmp_path, monkeypatch, capsys):
    def write(rows, d):
        d.mkdir(parents=True, exist_ok=True)
        (d / "2026-12-16.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    write(station("AC0G/B4", seed=1), tmp_path / "own" / "rows")
    write(station("AC0G/S", seed=2), tmp_path / "theirs")
    cfg = SimpleNamespace(key="AC0G-B4", reporter_id="AC0G/B4", output_dir=tmp_path / "own",
                          channels=[SimpleNamespace(name="4.4505MHz")])
    monkeypatch.setattr("chirp_recorder.config.load_instance", lambda key, etc: cfg)

    def go(*argv):
        rc = cli.main(["agree", "--instance", "AC0G-B4", "--since", SINCE, "--until", UNTIL,
                       "--json", *argv])
        out = capsys.readouterr()
        return rc, (json.loads(out.out) if out.out.strip() else None), out.err
    go.cfg, go.tmp = cfg, tmp_path
    return go


def test_with_a_neighbour(run):
    rc, d, _ = run("--neighbour", "AC0G/S", "--neighbour-rows", str(run.tmp / "theirs"))
    assert rc == 0
    assert (d["status"], d["basis"], d["neighbour"]) == ("pass", "neighbour", "AC0G/S")


def test_without_one(run):
    rc, d, _ = run()
    assert rc == 0
    assert (d["status"], d["basis"]) == ("pass", "alone")


def test_a_configured_channel_never_opened_fails(run):
    run.cfg.channels.append(SimpleNamespace(name="26.2510MHz"))
    rc, d, _ = run()
    assert rc == 1 and d["status"] == "fail"


@pytest.mark.parametrize("argv", [["--neighbour", "AC0G/S"], ["--neighbour-rows", "/x"],
                                  ["--neighbour", "AC0G/B4", "--neighbour-rows", "/x"]])
def test_half_a_neighbour_or_itself_is_refused(run, argv):
    rc, d, err = run(*argv)
    assert rc == 2 and d is None and "neighbour" in err
