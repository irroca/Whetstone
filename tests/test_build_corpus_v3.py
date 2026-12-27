import json
import re
from pathlib import Path

import pytest

from datatools import build_corpus_v3 as build
from datatools.fetch_evals import DECONTAMINATION_SETS
from datatools.prepare import MixtureSpec
from datatools.records import write_jsonl

PILOT = Path("records/v3_pilot/l40")
V3_SPECS = [Path(build.DEFAULT_SPEC), PILOT / "spec.json"]


@pytest.mark.parametrize("spec_path", V3_SPECS)
def test_v3_rejects_well_formed_but_truncated_benchmarks(spec_path, tmp_path, monkeypatch):
    spec = MixtureSpec.load(str(spec_path))
    monkeypatch.chdir(tmp_path)
    for path in spec.decontaminate["against"]:
        write_jsonl(path, [{"question": "Well formed but incomplete", "answer": "42"}])
    with pytest.raises(ValueError, match="eval.*checksum"):
        build.eval_inputs(spec)


@pytest.mark.parametrize("spec_path", V3_SPECS)
def test_v3_offline_verify_pins_all_pilot_eval_hashes(spec_path, tmp_path, monkeypatch):
    receipt = json.loads((PILOT / "verified.json").read_text())
    receipt["spec_sha256"] = build.sha256(spec_path)
    assert len(receipt["eval_sha256"]) == 7
    # Isolate the receipt checks. A transferred corpus has no raw benchmarks.
    monkeypatch.setattr(build, "eval_inputs", lambda *_: pytest.fail("read raw eval files"))
    monkeypatch.setattr(build, "OUTPUTS", [])
    monkeypatch.setattr(build, "check_packed", lambda *_: receipt["train_tokens"])
    marker = tmp_path / "verified.json"
    marker.write_text(json.dumps(receipt))
    assert build.verify(spec_path, tmp_path) == receipt
    for path in receipt["eval_sha256"]:
        changed = {**receipt["eval_sha256"], path: "0" * 64}
        marker.write_text(json.dumps({**receipt, "eval_sha256": changed}))
        with pytest.raises(ValueError, match="eval.*checksum"):
            build.verify(spec_path, tmp_path)


def test_v3_is_pinned_and_uses_python_shards_instead_of_leading_markdown():
    spec = MixtureSpec.load(build.DEFAULT_SPEC)
    sources = {s.name: s for s in spec.sources}
    assert spec.total_tokens == 32_000_000_000
    assert spec.tokenizer == "./tokenizer/v1_32k"
    assert all(re.fullmatch(r"[0-9a-f]{40}", s.hf["revision"]) for s in sources.values())
    assert set(spec.decontaminate["against"]) == {f"datasets/eval/{s}.jsonl" for s in DECONTAMINATION_SETS}
    assert sources["code"].hf["data_files"] == [f"stack-edu-{i:04d}.json.gz" for i in range(73, 85)]
    assert sources["code"].where == {"metadata.language": "Python"}
    assert sources["code"].weight == 0.2
    assert sources["zh_web"].weight == 0.2
    assert sources["en_web"].hf["name"] == "sample-100BT"
    assert sources["math"].weight + sources["infiwebmath"].weight == 0.25


def local_spec(root):
    raw, benchmark = root / "local.jsonl", root / "eval.jsonl"
    write_jsonl(str(raw), [{"text": f"book number {i} is a short sample from the library"} for i in range(1000)])
    write_jsonl(str(benchmark), [{"question": "A very different mathematical question for an exam", "answer": "42"}])
    spec = {
        "name": "tiny", "tokenizer": "./tokenizer/v1_32k", "total_tokens": 6000,
        "val_fraction": 0.1, "holdout_fraction": 0.1,
        "decontaminate": {"against": [str(benchmark)], "n": 13, "lcs_threshold": 0.6},
        "sources": [{"name": "books", "jsonl": str(raw), "weight": 1}],
    }
    path = root / "spec.json"
    path.write_text(json.dumps(spec))
    return path, spec


def test_local_build_verify_and_corruption(tmp_path):
    path, spec = local_spec(tmp_path)
    out = tmp_path / "out"
    args = ["--spec", str(path), "--out_dir", str(out)]
    build.main(["build", *args])
    receipt = json.loads((out / "verified.json").read_text())
    assert receipt["train_tokens"] > 4000
    assert receipt["eval_sha256"].keys() == set(spec["decontaminate"]["against"])
    build.main(["verify", *args])

    (out / "verified.json").write_text(json.dumps({**receipt, "train_tokens": 123}))
    with pytest.raises(ValueError, match="token count"):
        build.main(["verify", *args])
    (out / "verified.json").write_text(json.dumps(receipt))

    with open(out / "train.bin", "r+b") as fh:
        fh.seek(20)
        fh.write(b"\xff\xff")
    with pytest.raises(ValueError, match="train.bin"):
        build.main(["verify", *args])


@pytest.mark.parametrize("problem", ["empty", "malformed", "incomplete", "missing"])
def test_preflight_rejects_bad_eval_inputs_before_pull(tmp_path, problem):
    path, spec = local_spec(tmp_path)
    if problem == "empty":
        spec["decontaminate"]["against"] = []
        path.write_text(json.dumps(spec))
    else:
        (tmp_path / "eval.jsonl").write_text({"malformed": "???", "incomplete": '{"answer": "42"}', "missing": ""}[problem])
    with pytest.raises(ValueError, match="eval"):
        build.main(["build", "--spec", str(path), "--out_dir", str(tmp_path / "out")])
    assert not (tmp_path / "out" / "sources").exists()


def test_manifest_requires_every_source_to_fill_its_quota(tmp_path):
    path, _ = local_spec(tmp_path)
    spec = MixtureSpec.load(str(path))
    with pytest.raises(ValueError, match="books"):
        build.check_manifest(spec, {"sources": [{"name": "books", "tokens": 5999, "documents": 1}]})


def test_short_source_stops_before_split(tmp_path):
    from datatools import prepare

    path, spec = local_spec(tmp_path)
    spec["total_tokens"] = 999_999
    path.write_text(json.dumps(spec))
    out = tmp_path / "out"
    assert prepare.main([str(path), "--out_dir", str(out), "--require_full"]) == 1
    assert not (out / "train.jsonl").exists()


def test_parallel_build_collects_sources_once_in_spec_order(tmp_path):
    path, spec = local_spec(tmp_path)
    other = tmp_path / "other.jsonl"
    write_jsonl(str(other), [{"text": f"other number {i} is a long new sample from the library"} for i in range(1000)])
    spec["total_tokens"] = 12_000
    spec["sources"][0]["weight"] = 0.5
    spec["sources"].append({"name": "another", "jsonl": str(other), "weight": 0.5})
    path.write_text(json.dumps(spec))
    out = tmp_path / "out"
    args = ["--spec", str(path), "--out_dir", str(out), "--source_workers", "2"]
    build.main(["build", *args])
    manifest = json.loads((out / "manifest.json").read_text())
    assert [r["name"] for r in manifest["sources"]] == ["books", "another"]
    assert len(list((out / "sources").glob("*.done.json"))) == 2
    assert not list((out / ".pull").glob("**/*.jsonl"))
    build.main(["verify", *args])


@pytest.mark.parametrize("file_format", ["json.gz", "parquet"])
def test_resume_hf_source_restores_cursor_and_dedup_and_discards_torn_tail(tmp_path, monkeypatch, file_format):
    import gzip

    import datasets
    import pyarrow as pa
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    from datatools import prepare

    records = [{"text": f"sample {i}"} for i in range(14)]
    records[4] = records[1]  # Duplicate straddling the checkpoint.
    shards = []
    for i, rows in enumerate((records[:2], records[2:])):
        path = tmp_path / f"web-{i}.{file_format}"
        if file_format == "parquet":
            pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=2)
        else:
            with gzip.open(path, "wt") as output:
                output.writelines(json.dumps(row) + "\n" for row in rows)
        shards.append(str(path))
    spec = MixtureSpec.from_dict({
        "name": "test", "total_tokens": 9999, "sources": [
            {"name": "web", "weight": 1, "hf": {"path": "test/repo", "revision": "a" * 40}},
        ],
    })
    tokenizer = AutoTokenizer.from_pretrained("./tokenizer/v1_32k")
    monkeypatch.setattr(prepare, "TOKENIZE_BATCH", 3)
    monkeypatch.setattr(prepare, "CHECKPOINT_TOKENS", 1)
    load_dataset = datasets.load_dataset
    stream_rows = []
    should_fail = True

    class Stream:
        def __init__(self):
            self.data = load_dataset(file_format.split(".")[0], data_files=shards, split="train", streaming=True)

        def __iter__(self):
            for row in self.data:
                stream_rows.append(row)
                if should_fail and len(stream_rows) == 5:
                    raise ConnectionError("lost connection")
                yield row

        def state_dict(self):
            return self.data.state_dict()

        def load_state_dict(self, state):
            self.data.load_state_dict(state)

    monkeypatch.setattr(datasets, "load_dataset", lambda *args, **kwargs: Stream())
    path = str(tmp_path / "source.jsonl")
    with pytest.raises(ConnectionError):
        prepare.pull_source(spec, spec.sources[0], tokenizer, path)
    with open(path + ".partial", "ab") as output:
        output.write(b"torn write")
    stream_rows.clear()
    should_fail = False
    resumed = prepare.pull_source(spec, spec.sources[0], tokenizer, path)
    assert not (tmp_path / "source.jsonl.partial.cursor.json").exists()
    assert stream_rows == records[3:]
    other_path = str(tmp_path / "uninterrupted.jsonl")
    reference = prepare.pull_source(spec, spec.sources[0], tokenizer, other_path)
    assert resumed == reference
    assert resumed.exact_duplicates == 1
    assert (tmp_path / "source.jsonl").read_bytes() == (tmp_path / "uninterrupted.jsonl").read_bytes()
