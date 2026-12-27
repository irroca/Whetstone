import copy
import pytest


def test_skill_difference_in_differences_paired_by_transpose():
    from composition_contrasts import skill_contrast
    data = [dict(pair_id=k, orientation=o, index=i, axis=axis, kind="sum", question=f"{k}:{o}:{i}:{axis}",
                 answer="19", success=axis=="row") for k in range(3) for o in (0,1)
            for i in (0,1) for axis in ("row","column")]
    c = [dict(x, success=(x["axis"]=="column")) for x in reversed(data)]
    result = skill_contrast(data, c, "sum")
    assert result["pairs"] == 3 and result["effect"] == 2 and result["ci95"] == [2.,2.]
    null = skill_contrast(data, data, "sum")
    assert null["effect"] == 0. and null["ci95"] == [0.,0.]
    with pytest.raises(ValueError):
        skill_contrast(data[1:], c, "sum")
    wrong = copy.deepcopy(c)
    wrong[0]["answer"] = "20"
    with pytest.raises(ValueError):
        skill_contrast(data, wrong, "sum")


def test_factorial_contrasts_pair_all_methods_and_questions():
    from composition_contrasts import factorial
    def rows(a,b):
        return [dict(id=f"{k}-{o}", pair_id=k, family="grid2", question=str((k,o)),
                     answer="20", p_a=.9, samples={"free":[dict(success=t,verified=t) for t in [a,b]]})
                for k in (1,2) for o in (0,1)]
    arms = dict(joint=rows(False,False), split=rows(True,False), explore=rows(False,False),
                split_explore=rows(True,True)[::-1])
    result = factorial(arms)
    assert result["free_success"]["both_vs_joint"]["effect"] == 1
    assert result["free_verified"]["split_x_explore"]["ci95"] == [.5,.5]
    assert result["free_success"]["split_main"]["effect"] == .75
    assert result["free_success"]["explore_main"]["effect"] == .25
    arms["joint"][0]["question"] = "different"
    with pytest.raises(ValueError):
        factorial(arms)


def test_prompt_schedule_and_update_budget_checked():
    from composition_contrasts import costs
    log = [dict(step=i, updates=i, generated_tokens=31, prompts_sha256=str(i),
                groups_used=2, A_draws=6, B_draws=2, quota_changes=1, quota_rate=.5)
           for i in range(1,3)]
    result = costs({"joint":log, "split":log}, 2, 2, 4)
    assert result["joint"]["tokens"] == 62 and result["split"]["groups_used"] == 4
    wrong = [dict(log[0], prompts_sha256="other"),log[1]]
    with pytest.raises(ValueError):
        costs({"joint":log,"split":wrong}, 2, 2, 4)


def test_transfer_separates_execution_from_plan_selection_and_uses_question_pairs():
    from composition_contrasts import transfer
    def rows(p, a, b):
        return [dict(id=f"{i}-{o}",pair_id=i,question=f"{i}-{o}",answer="1",p_a=p,
                     samples={"A":[dict(verified=a,success=a)],"B":[dict(verified=b,success=b)]})
                for i in (0,1) for o in (0,1)]
    right = rows(.75,True,False)
    left = rows(.25,False,True)
    r = transfer(right,left)
    assert r["p_a"]["effect"] == .5
    assert r["A_success"]["effect"] == 1
    assert r["B_success"]["effect"] == -1
    assert r["gap_verified"]["effect"] == 2
    with pytest.raises(ValueError):
        transfer(right, left[1:])


def test_trace_diagnostic_separates_bad_arity_from_bad_subtotals_and_final_addition():
    from composition_contrasts import trace_errors
    table = [[65,21],[44,89],[29,11]]
    def draw(text):
        return dict(text=text, eos=True, choice=text[0])
    rows=[dict(family="grid2x3",values=table, answer="259",
               samples={"A":[draw("A:86,40=126"),draw("A:86,133,40=259")],
                        "B":[draw("B:104,112=216"),draw("B:138,121=258")],
                        "free":[draw("A:86,133,40=259"),draw("A:86,133,40=258")]})]
    out=trace_errors(rows)["3x2"]
    assert out["A"]["wrong_count"] == 1 and out["A"]["verified"] == 1
    assert out["B"]["wrong_subtotals"] == 1 and out["B"]["wrong_final"] == 1
    assert out["B"]["self_consistent"] == 1
    assert out["free"]["verified"] == out["free"]["wrong_final"] == 1
