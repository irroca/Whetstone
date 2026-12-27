import pytest


def test_force_subtotals_only_then_score_model_total():
    from scripts.rect_probe import probe_prefix, count
    r=dict(family="grid2x3",values=[[65,21],[44,89],[29,11]], answer="259")
    assert probe_prefix(r, "A", False) == "A"
    assert probe_prefix(r, "A", True) == "A:86,133,40="
    assert probe_prefix(r, "B", True) == "B:138,121="
    assert probe_prefix(dict(r,answer="not the answer"),"A", True) == "A:86,133,40="
    group = [dict(r,plan="A",oracle=True,completion="259",eos=True),
             dict(r, plan="B",oracle=False,completion=":138,121=259",eos=True),
             dict(r, plan="B",oracle=False,completion=":138,121=259",eos=False)]
    assert count(group)["3x2"]["A_oracle"] == {"passed":1,"draws":1}
    assert count(group)["3x2"]["B_only"] == {"passed":1,"draws":2}
    with pytest.raises(ValueError):
        probe_prefix(dict(r,family="grid2"),"A",True)
