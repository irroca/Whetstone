"""Check the composition dataset, strict final-outcome grader and paired interventions."""
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json

import pytest


def api():
    assert importlib.util.find_spec("composition_tasks"), "composition generator is missing"
    import composition_tasks
    return composition_tasks


ROW = dict(family="grid2", values=[[12, 34], [56, 78]], question="12,34\n56,78", answer="180")
SIZES = dict(sft=22, rl=11, dev=12, test=14, ood=20, dev_hard=10)


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_outcome_reward_and_verified_computation_are_independent():
    c = api()
    assert c.PLANS == ("A", "B")
    assert c.solution(ROW, "A") == "A:46,134=180"
    assert c.solution(ROW, "B") == "B:68,112=180"
    for plan in c.PLANS:
        result = c.grade(ROW, c.solution(ROW, plan), True)
        assert result["plan"] == plan and result["format_ok"] and result["success"] and result["verified"]
        assert result["step_correct"] == [True, True]
    bad = c.grade(ROW, "A:68,112=180", True)
    assert bad["success"] and not bad["verified"]
    assert bad["step_correct"] == [False, False]
    wrong = c.grade(ROW, "A:46,134=181", True)
    assert wrong["format_ok"] and not wrong["success"] and not wrong["verified"]
    cut = c.grade(ROW, c.solution(ROW, "A"), False)
    assert cut["format_ok"] and cut["correct"] and not cut["success"] and not cut["verified"]
    for text in (None, "", "C:46,134=180", "A:46=180", "B:46,134,2=180", "A:46,134=180\n",
                 "A:46,134=180 and more", "AB:46,134=180", "A:46,134=0180", "A:46,134=１８０",
                 "A:46,134=180=180", "A:46,134=180.0", "A:46,134=" + "1" * 5000):
        result = c.grade(ROW, text, True)
        assert not result["success"] and not result["verified"]
    with pytest.raises(ValueError):
        c.solution(ROW, "C")


def test_cli_frozen_eval_splits_transpose_and_balanced_demonstrations(tmp_path):
    c = api()
    out = tmp_path / "data"
    args = ["--out_dir", str(out), "--seed", "2026", *[s for k, v in SIZES.items() for s in ("--"+k, str(v))]]
    assert c.main(args) == 0
    m = json.loads((out / "manifest.json").read_text())
    assert m["sizes"] == SIZES and m["seed"] == 2026
    for key, checksum in m["files"].items():
        assert hashlib.sha256((out / key).read_bytes()).hexdigest() == checksum
    ids = set()
    used = set()
    for split, n in SIZES.items():
        f = "sft_tasks" if split == "sft" else split
        rows = read(out / (f + ".jsonl"))
        assert len(rows) == n
        pairs = defaultdict(list)
        facts = set()
        for r in rows:
            assert r["id"] not in ids
            ids.add(r["id"])
            pairs[r["pair_id"]].append(r)
            flat = sum(r["values"], [])
            facts.add(tuple(sorted(flat)))
            assert str(sum(flat)) == r["answer"]
            if split in ("sft", "rl", "dev", "test"):
                assert r["family"] == "grid2" and len(flat) == 4 and all(10 <= x <= 99 for x in flat)
                assert r["question"] == "\n".join(",".join(map(str, a)) for a in r["values"])
            for p in c.PLANS:
                assert c.grade(r, c.solution(r, p), True)["verified"]
        assert not used & facts
        used |= facts
        if split in ("sft", "rl"):
            assert len(facts) == len(pairs) == n
        else:
            assert len(facts) == len(pairs) == n // 2
            for x, y in pairs.values():
                assert y["values"] == [list(row) for row in zip(*x["values"])]
                assert c.solution(x, "A")[1:] == c.solution(y, "B")[1:]
                assert c.solution(x, "B")[1:] == c.solution(y, "A")[1:]
    counts = Counter()
    for row, record in zip(read(out / "sft_tasks.jsonl"), read(out / "sft.jsonl"), strict=True):
        convo = record["conversations"]
        assert [m["role"] for m in convo] == ["system", "user", "assistant"]
        assert convo[:-1] == c.messages(row) and convo[1]["content"] == row["question"]
        g = c.grade(row, convo[-1]["content"], True)
        assert g["verified"]
        counts[g["plan"]] += 1
    assert counts == {"A": 11, "B": 11}
    c.main(args)
    c.build(tmp_path / "larger", seed=2026, **{**SIZES, "sft": 33, "rl": 47})
    for f in ("test", "dev", "dev_hard", "ood"):
        assert (out / (f + ".jsonl")).read_bytes() == (tmp_path / "larger" / (f + ".jsonl")).read_bytes()
    (out / "rl.jsonl").write_text("changed")
    with pytest.raises(FileExistsError):
        c.main(args)


def test_odd_paired_split_refuses_partial_pair(tmp_path):
    with pytest.raises(ValueError, match="even"):
        api().build(tmp_path / "bad", seed=5, **{**SIZES, "dev": 3})
    assert not (tmp_path / "bad").exists()


def test_distribution_extension_has_two_distinct_programs_and_a_swap_pair(tmp_path):
    c = api()
    row = dict(family="distribute", values=[12, 34, 11], question="(12+34)*11", answer="506")
    assert c.solution(row, "A") == "A:46=506"
    assert c.solution(row, "B") == "B:132,374=506"
    assert c.grade(row, "A:46=506", True)["verified"]
    assert c.grade(row, "B:132,374=506", True)["verified"]
    assert c.grade(row, "A:45=506", True)["success"]
    assert not c.grade(row, "A:45=506", True)["verified"]
    assert not c.grade(row, "A:132,374=506", True)["format_ok"]
    assert not c.grade(row, "B:46=506", True)["format_ok"]
    assert "乘" in c.messages(row)[0]["content"]

    out = tmp_path / "distribution"
    c.main(["--out_dir", str(out), "--sft", "12", "--rl", "6", "--dev", "4", "--test", "6",
            "--ood", "4", "--dev_hard", "4", "--train_families", "grid2", "distribute",
            "--hard_families", "distribute"])
    tasks = read(out / "sft_tasks.jsonl")
    assert Counter(r["family"] for r in tasks) == {"grid2": 6, "distribute": 6}
    reserved = set()
    for split in ("dev_hard", "ood"):
        rows = read(out / f"{split}.jsonl")
        for i in (0, 2):
            x, y = rows[i:i+2]
            assert x["family"] == y["family"] == "distribute" and x["pair_id"] == y["pair_id"]
            a, b, factor = x["values"]
            assert y["values"] == [b, a, factor]
            assert x["answer"] == y["answer"] == str((a+b)*factor)
            assert x["question"] == f"({a}+{b})*{factor}"
            key = tuple(sorted(x["values"]))
            assert key not in reserved
            reserved.add(key)
    for row in tasks + read(out / "rl.jsonl"):
        if row["family"] == "distribute":
            assert tuple(sorted(row["values"])) not in reserved


def test_rectangular_program_lengths_and_development_family_choice(tmp_path):
    c = api()
    row = dict(family="grid2x3", values=[[10, 12, 13], [21, 22, 24]], answer="102")
    assert c.solution(row, "A") == "A:35,67=102"
    assert c.solution(row, "B") == "B:31,34,37=102"
    assert not c.grade(row, "B:35,67=102", True)["format_ok"]
    assert c.grade(row, "B:31,34,37=102", True)["verified"]
    counts = c.build(tmp_path / "v", 71, train_families=["grid2_3d", "grid3", "stores", "products"],
                     eval_family="grid2_3d", hard_families=["grid2x3"], **SIZES)
    assert counts["families"]["dev"] == {"grid2_3d": 12}
    assert counts["families"]["test"] == {"grid2_3d": 14}
    assert counts["families"]["dev_hard"] == {"grid2x3": 10}
    assert counts["families"]["ood"] == {"grid2x3": 20}
    for row in read(tmp_path / "v/sft_tasks.jsonl"):
        vals = sum(row["values"], [])
        if row["family"] == "grid2_3d":
            assert len(vals) == 4 and all(100 <= x <= 999 for x in vals)
        elif row["family"] == "grid3":
            assert len(vals) == 9 and all(10 <= x <= 99 for x in vals)
        else:
            assert all(str(x) in row["question"] for x in vals)
            assert "甲" in row["question"] and "乙" in row["question"]


def test_formal_tokenizer_prefix_and_supervision_alignment(tmp_path):
    from transformers import AutoTokenizer
    from dataset import SFTDataset

    c = api()
    out = tmp_path / "all"
    c.build(out, seed=2026, train_families=(*c.GRIDS, "distribute"), **SIZES)
    tok = AutoTokenizer.from_pretrained("tokenizer/v1_32k", local_files_only=True)
    assert tok.tokenize("A:") == ["A", ":"] and tok.tokenize("B:") == ["B", ":"]
    ds = SFTDataset(out / "sft.jsonl", tok, max_length=128)
    for i, row in enumerate(read(out / "sft_tasks.jsonl")):
        prompt = tok.apply_chat_template(c.messages(row), tokenize=False, add_generation_prompt=True)
        ids = tok(prompt, add_special_tokens=False).input_ids
        x, y, mask = ds[i]
        assert x[:len(ids)].tolist() == ids
        assert mask.nonzero()[0].item() == len(ids)-1
        assert tok.eos_token_id in y[mask.bool()]
        assert y[len(ids)-1].item() in [tok.convert_tokens_to_ids(p) for p in c.PLANS]
