from collections import Counter
import json
import re

import numpy as np
import pytest
from transformers import AutoTokenizer

from composition_tasks import build as tasks
from datatools import composition_cpt as cpt
from datatools.records import write_jsonl
from datatools.tokenize_corpus import load_token_meta, tokenize_corpus
from dataset import MemmapPretrainDataset
from plan_tasks import sha256


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained("tokenizer/v1_32k", local_files_only=True)


@pytest.fixture
def inputs(tmp_path, tok):
    raw = tmp_path / "train.jsonl"
    write_jsonl(str(raw), ({"text": f"Document {i}. " + "自然文本 " * 25} for i in range(1200)))
    tokenize_corpus([str(raw)], tok, str(tmp_path / "train"))
    directory = tmp_path / "tasks"
    tasks(directory, sft=20, rl=21, dev=6, dev_hard=12, test=8, ood=10)
    write_jsonl(str(directory / "dev_new.jsonl"), [{"values": [91, 93, 92]}, {"values": [[42, 55], [23, 76]]}])
    return dict(train_bin=tmp_path / "train.bin", task_dir=directory, out_dir=tmp_path / "cpt",
                tokenizer=tok, target_tokens=65539, max_seq_len=129, probe_tables=8, seed=22)


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def unpack(path, tok):
    data = np.fromfile(path.with_suffix(".bin"), dtype=load_token_meta(str(path))["dtype"])
    idx = np.fromfile(path.with_suffix(".idx"), dtype=np.uint64)
    assert idx[0] == 0 and idx[-1] == len(data)
    docs = []
    for a, b in zip(idx[:-1], idx[1:]):
        doc = data[a:b].tolist()
        assert doc[0] == tok.bos_token_id and doc[-1] == tok.eos_token_id
        docs.append(tok.decode(doc[1:-1]))
    return docs


@pytest.mark.parametrize("digits", [2, 3])
def test_cli_equal_budgets_axes_tables_answers_and_shared_replay(inputs, tok, digits):
    args = [v for k, val in inputs.items() if k != "tokenizer" for v in ("--"+k, str(val))]
    assert cpt.main(args + (["--digits", "3"] if digits == 3 else [])) == 0
    out = inputs["out_dir"]
    report = json.loads((out / "manifest.json").read_text())
    assert report["windows"] == 512 and report["effective_targets"] == 65536
    budget = report["treatment_tokens"]
    assert report["digits"] == digits
    assert 6553 - (460 if digits == 2 else 560) < budget <= 6553 and report["common_targets"] + budget == 65536
    assert set(report["arms"]) == {"N", "B", "R", "C", "XR", "XC", "J"}
    for name, digest in report["sha256"].items():
        assert sha256(out / name) == digest
    blocked, hashes = cpt.exclusions(inputs["task_dir"])
    assert hashes == report["task_sha256"]
    assert "dev_hard.jsonl" in hashes and {(91, 92, 93), (23, 42, 55, 76)} <= blocked
    probe = read(out / "skill_eval.jsonl")
    reserved = Counter(cpt.key(r["values"]) for r in probe)
    assert all(len(str(x)) == digits for table in reserved for x in table)
    assert len(probe) == 64 and len(reserved) == 4 and set(reserved.values()) == {16}
    assert not blocked.intersection(reserved)
    assert Counter((r["kind"], r["axis"]) for r in probe) == {
        (kind, axis): 16 for kind in ("sum", "lookup") for axis in ("row", "column")}
    all_tables, answers, replays = {}, {}, {}
    for arm in report["arms"]:
        packed = MemmapPretrainDataset(str(out / (arm + ".bin")), tok, max_length=129)
        assert len(packed) == 512 and packed.num_tokens == 65537
        docs = unpack(out / arm, tok)
        replays[arm] = [text for text in docs if "\n" not in text]
        assert docs[0] == replays[arm][0]
        all_tables[arm], answers[arm] = [], []
        axes = Counter()
        for text in docs:
            if "\n" not in text:
                continue
            top, bottom, line = text.split("\n")
            table = [list(map(int, row.split(","))) for row in (top, bottom)]
            assert cpt.key(table) not in reserved and cpt.key(table) not in blocked
            assert len(set(cpt.key(table))) == 4
            assert all(len(str(x)) == digits for x in cpt.key(table))
            question, answer = line.split(" = ")
            axis = question.split()[0]
            assert axis in ("row", "column")
            axes[axis] += len(tok(text, add_special_tokens=False).input_ids) + 2
            oriented = table if axis == "row" else list(zip(*table))
            if arm == "J":
                assert question == axis + " sums"
                assert answer == ",".join(str(sum(row)) for row in oriented)
                continue
            m = re.fullmatch(r"(row|column) ([12]) (sum|first|last)( value)?", question)
            assert m
            pair = oriented[int(m[2]) - 1]
            if arm.startswith("X"):
                assert m[3] in ("first", "last")
                assert int(answer) == pair[0 if m[3] == "first" else 1]
            else:
                assert m[3] == "sum" and int(answer) == sum(pair)
            all_tables[arm].append((top, bottom, m[2]))
            answers[arm].append(answer)
        if arm != "N":
            assert sum(axes.values()) == budget
        if arm not in ("N", "J"):
            assert axes["row"] * 10 == budget * {"B": 5, "R": 8, "C": 2, "XR": 8, "XC": 2}[arm]
    assert replays["B"] == replays["R"] == replays["C"] == replays["J"] == replays["XR"] == replays["XC"]
    assert not (Counter(replays["B"]) - Counter(replays["N"]))
    assert all_tables["R"] == all_tables["C"] == all_tables["B"] == all_tables["XR"] == all_tables["XC"]
    assert Counter(answers["R"]) == Counter(answers["C"]) == Counter(answers["B"])
    assert Counter(answers["XR"]) == Counter(answers["XC"])
    with pytest.raises(FileExistsError):
        cpt.build(**inputs)


def test_rejects_corruption_or_impossible_budget(inputs):
    for changes in (dict(target_tokens=512), dict(probe_tables=3), dict(skill_fraction=1.0)):
        with pytest.raises(ValueError):
            cpt.build(**{**inputs, **changes})
    (inputs["task_dir"] / "dev_hard.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="checksum"):
        cpt.build(**inputs)
    assert not inputs["out_dir"].exists()


def test_formal_scale_schedule_and_exact_joint_budget():
    for budget in (6553, 32768, 131072, 1999872):
        pairs, treatment = cpt.schedule(2026, set(), budget)
        assert 0 <= budget - treatment < 460
        assert len(pairs) % 10 == 0
        assert len({cpt.key(p["table"]) for p in pairs}) == len(pairs)
        joint = list(cpt.joint(pairs, treatment, 2026))
        assert sum(46 + sum(x >= 100 for x in [*map(sum, t), *map(sum, zip(*t))]) for t in joint) == treatment


def test_impossible_joint_budget_with_exact_half_document_remainder_fails():
    # The 50 tables cost 2442 tokens. Removing three saves at most 150,
    # removing four saves at least 184. Cycling between +/-25 cannot fix it.
    pairs, budget = cpt.schedule(34, set(), 2300)
    assert budget == 2270
    with pytest.raises(ValueError, match="joint subtotal budget"):
        cpt.joint(pairs, budget, 34)


@pytest.mark.parametrize("digits", [2, 3])
def test_small_budget_joint_top_up_is_frozen_and_disjoint(digits):
    base = 46 + 12 * (digits - 2)
    for seed in (0, 1, 34, 2026):
        used = set()
        blocked = {cpt.key(row["values"]) for row in cpt.probe_rows(seed, 8, used, digits)}
        pairs, budget = cpt.schedule(seed, used, 6553, digits)
        tables = cpt.joint(pairs, budget, seed, used.copy(), digits)
        assert tables == cpt.joint(pairs, budget, seed, used.copy(), digits)
        keys = {cpt.key(t) for t in tables}
        assert not blocked & keys and len(keys) == len(tables)
        assert sum(base + sum(sum(x) >= 10**digits for x in [*t, *zip(*t)]) for t in tables) == budget


def test_holdout_blocks_both_orders_of_all_probe_additions_including_joint_top_up(inputs, tok):
    inputs.update(seed=34, target_tokens=26214, probe_tables=128)
    args = [v for k, val in inputs.items() if k != "tokenizer" for v in ("--"+k, str(val))]
    assert cpt.main(args + ["--holdout_probe_sums"]) == 0
    out = inputs["out_dir"]
    report = json.loads((out / "manifest.json").read_text())
    assert report["holdout_probe_sums"] and report["joint_only_tables"] > 0
    blocked = set()
    for row in read(out / "skill_eval.jsonl"):
        table = row["values"]
        blocked.update(tuple(sorted(pair)) for pair in [*table, *zip(*table)])
    counts = report["probe_sum_overlap"]
    assert counts["unique_probe_pairs"] == len(blocked)
    assert counts["single"]["seen_items"] == counts["joint"]["seen_items"] == 0
    for arm in ("B", "R", "C", "XR", "XC", "J"):
        for text in unpack(out / arm, tok):
            if "\n" not in text:
                continue
            table = [list(map(int, line.split(","))) for line in text.split("\n")[:2]]
            assert all(tuple(sorted(pair)) not in blocked for pair in [*table, *zip(*table)])
    baseline = cpt.build(**{**inputs, "out_dir": out.with_name("baseline")})
    assert not baseline["holdout_probe_sums"]
    assert baseline["sha256"]["skill_eval.jsonl"] == report["sha256"]["skill_eval.jsonl"]
    assert baseline["probe_sum_overlap"]["single"]["seen_items"] > 0
