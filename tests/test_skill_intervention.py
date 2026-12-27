from collections import Counter
import json
from pathlib import Path
import re

import numpy as np
import pytest
from transformers import AutoTokenizer

from dataset import MemmapPretrainDataset
from datatools import skill_intervention as skill
from datatools.records import write_jsonl
from datatools.tokenize_corpus import load_token_meta, tokenize_corpus
from plan_tasks import build as build_arith, fact, sha256, step_facts


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained("tokenizer/v1_32k", local_files_only=True)


@pytest.fixture
def inputs(tmp_path, tokenizer):
    text = tmp_path / "train.jsonl"
    write_jsonl(str(text), ({"text": f"Training document {i}. " + "世界 hello. " * 12} for i in range(200)))
    tokenize_corpus([str(text)], tokenizer, str(tmp_path / "train"))
    build_arith(tmp_path / "arith", 7, sft=55, rl=50, dev=21, test=19, ood=12)
    return dict(train_bin=tmp_path / "train.bin", arith_dir=tmp_path / "arith",
                out_dir=tmp_path / "study", tokenizer=tokenizer, seed=17,
                target_tokens=4100, max_seq_len=65, eval_per_type=6)


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def documents(prefix):
    meta = load_token_meta(str(prefix))
    offsets = np.fromfile(prefix.with_suffix(".idx"), dtype=np.uint64)
    tokens = np.fromfile(prefix.with_suffix(".bin"), dtype=meta["dtype"])
    return [tokens[a:b].tolist() for a, b in zip(offsets[:-1], offsets[1:])]


def test_offline_cli_packs_exact_equal_budgets_and_preserves_shared_docs(inputs, tokenizer, monkeypatch):
    # Guard against accidentally using the general corpus verification path,
    # which reads held-out data. No val/holdout file is needed by the CLI.
    original = Path.open

    def guard(path, *args, **kwargs):
        assert not path.name.startswith(("val.", "holdout."))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guard)
    args = [s for k, v in inputs.items() if k != "tokenizer" for s in ("--" + k, str(v))]
    assert skill.main(args) == 0
    out = inputs["out_dir"]
    report = json.loads((out / "manifest.json").read_text())
    assert report["effective_targets"] == 4096 and report["windows"] == 64
    for f, digest in report["sha256"].items():
        assert sha256(out / f) == digest
    for f, digest in report["train_sha256"].items():
        assert sha256(inputs["train_bin"].parent / f) == digest

    audit = rows(out / "replay.jsonl")
    replay = documents(inputs["train_bin"])
    assert len({r["doc"] for r in audit}) == len(audit)
    common = [replay[r["doc"]][:r["kept"]-1] + [tokenizer.eos_token_id] for r in audit if r["source"] == "common"]
    full, steps = set(), set()
    for name in ("sft_tasks", "rl", "dev", "test", "ood"):
        for r in rows(inputs["arith_dir"] / f"{name}.jsonl"):
            full.add(fact(r["a"], r["op"], r["b"]))
            if name in ("sft_tasks", "rl"):
                steps.update(step_facts(r["a"], r["op"], r["b"]))
    probe = rows(out / "single_step_eval.jsonl")
    assert Counter(r["kind"] for r in probe) == {k: 6 for k in skill.RHS}
    reserved = {fact(r["a"], r["op"], r["b"]) for r in probe}
    assert len(reserved) == 24 and not reserved & (full | steps)

    for arm in "NBCF":
        data = MemmapPretrainDataset(str(out / f"{arm}.bin"), tokenizer, max_length=65)
        assert len(data) == 64 and data.num_tokens == 4097
        docs = documents(out / arm)
        assert docs[0] == common[0]
        natural = []
        quotas, facts = Counter(), Counter()
        for doc in docs:
            assert doc[0] == tokenizer.bos_token_id and doc[-1] == tokenizer.eos_token_id
            text = tokenizer.decode(doc[1:-1])
            if text.startswith("Training"):
                natural.append(doc)
                continue
            match = re.fullmatch(r"(\d+) ([+-]) (\d+) = (\d+)", text)
            assert match and arm != "N"
            a, op, b, answer = int(match[1]), match[2], int(match[3]), int(match[4])
            assert 100 <= a <= 999 and answer == (a+b if op == "+" else a-b)
            key = fact(a, op, b)
            assert key not in full | reserved
            facts[key] += 1
            if b in skill.RHS["coarse"]:
                quotas["coarse"] += len(doc)
            else:
                assert any(b in skill.RHS[k] for k in ("hundreds", "tens", "units"))
                quotas["fine"] += len(doc)
        observed = report["arms"][arm]
        assert observed["unique_facts"] == len(facts)
        assert observed["repeats"] == sum(facts.values()) - len(facts)
        if arm == "N":
            assert not quotas and all(d in natural for d in common)
        else:
            assert natural == common
            assert sum(quotas.values()) == report["treatment_tokens"] == 409
            assert quotas["coarse"] == 409 * {"B": 5, "C": 8, "F": 2}[arm] // 10
    with pytest.raises(FileExistsError):
        skill.build(**inputs)


def test_eval_is_frozen_before_sampling_and_carry_is_directional(inputs):
    full, steps = skill.exclusion_sets(inputs["arith_dir"])
    first = skill.reserve_eval(23, 4, full | steps)
    assert first == skill.reserve_eval(23, 4, full | steps)
    assert skill.has_carry(900, "+", 100)
    assert skill.has_carry(309, "+", 1)
    assert skill.has_carry(300, "-", 10)
    assert not skill.has_carry(330, "-", 10)


def test_repeat_count_and_exact_remainder_do_not_truncate_equations():
    pool = [(i, [i] * (13 + i % 2)) for i in range(100)]
    draws = skill.exact_draw(pool, 1024, 3)
    assert sum(len(ids)+2 for _, ids in draws) == 1024
    assert set(Counter(i for i, _ in draws).values()) == {1, 3}
    assert all(entry in pool for entry in draws)
    with pytest.raises(ValueError, match="whole equations"):
        skill.exact_draw(pool, 7, 3)


def test_small_quotas_have_enough_distinct_short_subtraction_examples(tokenizer):
    # With only 128 examples per stratum, this seed used to fail at 81 tokens.
    pools = skill.pools(tokenizer, seed=42, excluded=set(), budget=409)
    for pool in pools.values():
        for quota in range(80, 96):
            draws = skill.exact_draw(pool, quota, 1)
            assert sum(len(ids) + 2 for _, ids in draws) == quota
            assert len(set(row for row, _ in draws)) == len(draws)


def test_refuses_unverified_inputs_and_conflicting_budgets(inputs):
    def run(**changes):
        skill.build(**{**inputs, **changes})

    with pytest.raises(ValueError, match="effective"):
        run(target_tokens=1024)
    with pytest.raises(ValueError, match="even"):
        run(eval_per_type=5)
    with pytest.raises(ValueError, match="train.bin"):
        run(train_bin=inputs["train_bin"].with_name("val.bin"))
    with pytest.raises(ValueError, match="replacement"):
        run(target_tokens=999999)
    (inputs["arith_dir"] / "dev.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="checksum"):
        run()
    index = inputs["train_bin"].with_suffix(".idx")
    index.write_bytes(index.read_bytes()[:-8])
    with pytest.raises(ValueError, match="offsets"):
        run()
    assert not inputs["out_dir"].exists()
