import json
from pathlib import Path
import pytest


def test_protocol_is_isolated_and_dry(tmp_path, monkeypatch, capsys):
    from scripts import confirm_composition as protocol
    monkeypatch.chdir(tmp_path)
    protocol.main([])
    text = capsys.readouterr().out
    assert "grid2x3" in text and "--holdout_probe_sums" in text
    assert "--seeds 1 2 3" in text and "--device cuda" in text
    assert "--run" not in text and not list(tmp_path.iterdir())


def test_gate_uses_all_seeds_and_both_directions():
    from scripts.confirm_composition import gate
    assert gate([(.1,.2),(.2,.2),(.1,.2)])
    assert not gate([(.8,.1),(.8,.1),(.8,-.2)])
    assert not gate([(.01,.05)]*3)
    with pytest.raises(ValueError):
        gate([(.9,.9)])


def test_no_rl_on_failed_manipulation(monkeypatch,tmp_path):
    from scripts import confirm_composition as protocol
    monkeypatch.chdir(tmp_path)
    runs = []
    monkeypatch.setattr(protocol.study,"main",lambda argv: runs.append(argv))
    monkeypatch.setattr(protocol, "measure", lambda: [(.7,.8),(.7,.7),(-.01,.7)])
    assert protocol.main(["--run"]) == 0
    assert all("rl" not in c for c in runs)
    assert not json.loads((protocol.OUT/"decision.json").read_text())["proceed"]
    monkeypatch.setattr(protocol,"measure",lambda: [(.3,.4)]*3)
    assert protocol.main(["--run"]) == 0
    assert len([c for c in runs if "rl" in c]) == 1
