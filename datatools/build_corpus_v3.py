"""Build or verify the bilingual 32B pretraining mixture.

Run from the repository root. The network stages only use public datasets::

    env -u HF_HUB_OFFLINE HF_HUB_DISABLE_IMPLICIT_TOKEN=1 python -m datatools.fetch_evals --decontamination_only
    env -u HF_HUB_OFFLINE HF_HUB_DISABLE_IMPLICIT_TOKEN=1 python -m datatools.build_corpus_v3 build --source_workers 2
    HF_HUB_OFFLINE=1 python -m datatools.build_corpus_v3 verify

The source budget is measured before splitting. The verified train token count
includes BOS/EOS, validation and holdout are separate. Copy verified.json and
its listed files to verify a transfer without the raw inputs or a Hub connection.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from .prepare import DONE_SUFFIX, MixtureSpec, finished_report, lock_out_dir, write_json_atomic
from .records import TASK, ReadStats, read_jsonl, validate
from .tokenize_corpus import check_tokenizer, load_token_meta, tokenize_corpus

DEFAULT_SPEC = "configs/mixture_v3.json"
# Exact post-conversion JSONL from records/v3_pilot/l40/verified.json. Keeping
# these here lets the training host verify a transfer without raw benchmarks.
V3_MIXTURES = {"v3-bilingual-math-code", "v3-preflight-64M"}
V3_EVAL_SHA256 = {
    "datasets/eval/gsm8k.jsonl": "d3d8a700267e09ff01b2049f371cebf49e904b978ab994bc798e0b8b51728963",
    "datasets/eval/humaneval.jsonl": "c6536d393040aa7bc7221047094484ef5210d237db6a3195107231673fa544c5",
    "datasets/eval/math500.jsonl": "d29e2d0f92e4104483cf2269431fb783a2fa0befa7bbdc904d99ad7561458f6c",
    "datasets/eval/mbpp.jsonl": "5776d00c975d5d36d5e664b995d74f28c2cd0aa9c69e4b849b0a2bb0c20f5f71",
    "datasets/eval/mmlu.jsonl": "4460cfb1a9a04ac7b060bfdf65cb36c69e0db5524fe370a7ed416607bcfbe72c",
    "datasets/eval/tal_scq5k_cn.jsonl": "ed4c9895e06bb032502c8407e197f5f87bc783eb1db8935f7fe7e9d5098d6135",
    "datasets/eval/tal_scq5k_en.jsonl": "2efd4b4c1cb645c58bf22af087a080c94ff65ab7b3a284ee3a95769cba2f0c17",
}
SPLITS = ("train", "val", "holdout")
OUTPUTS = ["manifest.json", "holdout.jsonl", *(
    f"{split}.{suffix}" for split in SPLITS for suffix in ("bin", "idx", "meta.json")
)]


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_eval_hashes(spec: MixtureSpec, hashes: dict[str, str]) -> None:
    if not isinstance(hashes, dict) or set(hashes) != set(spec.decontaminate["against"]):
        raise ValueError("eval files differ from the mixture spec")
    if spec.name in V3_MIXTURES and hashes != V3_EVAL_SHA256:
        changed = sorted(path for path in hashes.keys() | V3_EVAL_SHA256.keys()
                         if hashes.get(path) != V3_EVAL_SHA256.get(path))
        raise ValueError(f"v3 eval checksum mismatch against the L40 preflight: {changed}")


def eval_inputs(spec: MixtureSpec) -> dict[str, str]:
    """Fail before expensive pulls if any benchmark failed to materialize."""
    paths = spec.decontaminate.get("against")
    if not paths:
        raise ValueError("missing eval files in decontaminate.against")
    result = {}
    for path in paths:
        stats = ReadStats()
        for record in read_jsonl(path, stats):
            if record.schema != TASK or validate(record.data):
                raise ValueError(f"invalid eval row in {path}:{record.line_no}")
        if not stats.parsed or stats.malformed:
            raise ValueError(f"empty or malformed eval file: {path}")
        result[path] = sha256(Path(path))
    check_eval_hashes(spec, result)
    return result


def check_manifest(spec: MixtureSpec, manifest: dict) -> None:
    by_name = {s["name"]: s for s in manifest["sources"]}
    for source in spec.sources:
        report = by_name.get(source.name)
        if not report or report["tokens"] < spec.token_budget(source) or report["documents"] <= 0:
            raise ValueError(f"{source.name} did not fill its token budget")
    split = manifest["split"]
    if not split["eval_items"] or any(split["counts"].get(s, 0) <= 0 for s in SPLITS):
        raise ValueError("empty eval index or corpus split")
    if sum(split["counts"].values()) + split["contaminated_removed"] != sum(s["documents"] for s in by_name.values()):
        raise ValueError("split and source document counts disagree")


def parallel_pull(spec: MixtureSpec, out: Path, prepare: list[str], workers: int) -> None:
    """One subprocess per active source, each with its own lock and resumable cursor.

    Promote completed files under the shared output lock. The normal prepare
    pass then rechecks the markers and merges sources in specification order.
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(spec.tokenizer, local_files_only=True)
    out.mkdir(parents=True, exist_ok=True)
    lock = lock_out_dir(str(out))
    if lock is None:
        raise RuntimeError(f"another process is writing {out}")
    with lock:
        target = out / "sources"
        target.mkdir(exist_ok=True)
        env = {**os.environ, "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
               "MKL_NUM_THREADS": "2", "RAYON_NUM_THREADS": "2", "NUMEXPR_NUM_THREADS": "2",
               "WHETSTONE_ARROW_THREADS": "2", "PYTHONUNBUFFERED": "1"}

        def pull(source):
            stage = out / ".pull" / source.name
            name = f"{source.name}.jsonl"
            subprocess.run([*prepare, "--only", source.name, "--out_dir", str(stage),
                            "--progress_every", "15000", "--require_full"], env=env, check=True)
            for suffix in ("", DONE_SUFFIX):
                os.replace(stage / "sources" / (name + suffix), target / (name + suffix))

        todo = [source for source in spec.sources if not finished_report(
            spec, source, tokenizer, str(target / f"{source.name}.jsonl"))]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(pull, sorted(todo, key=spec.token_budget, reverse=True)))


def pack(spec: MixtureSpec, out: Path) -> int:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(spec.tokenizer, local_files_only=True)
    for split in SPLITS:
        prefix = str(out / split)
        tokenize_corpus([prefix + ".jsonl"], tokenizer, prefix, tokenizer_path=spec.tokenizer,
                        batch_size=128, progress_every=100_000)
    return check_packed(spec, out)


def check_packed(spec: MixtureSpec, out: Path) -> int:
    from transformers import AutoTokenizer

    manifest = json.loads((out / "manifest.json").read_text())
    check_manifest(spec, manifest)
    tokenizer = AutoTokenizer.from_pretrained(spec.tokenizer, local_files_only=True)
    train_tokens = 0
    for split in SPLITS:
        prefix = str(out / split)
        meta = load_token_meta(prefix)
        check_tokenizer(meta, tokenizer, prefix)
        if meta["skipped"] or meta["num_docs"] != manifest["split"]["counts"][split]:
            raise ValueError(f"{split} dropped records during tokenization")
        offsets = np.memmap(prefix + ".idx", mode="r", dtype=np.uint64)
        if (len(offsets) != meta["num_docs"] + 1 or offsets[0] != 0
                or offsets[-1] != meta["num_tokens"] or np.any(offsets[1:] <= offsets[:-1])):
            raise ValueError(f"invalid document offsets for {split}")
        if split == "train":
            train_tokens = meta["num_tokens"]
            # Small hash splits and LCS removals can move realized proportions.
            # A large shortfall indicates a data or contamination problem.
            fraction = 1 - spec.val_fraction - spec.holdout_fraction
            for source in spec.sources:
                actual = meta["sources"].get(source.name, {}).get("tokens", 0)
                if actual < 0.95 * fraction * spec.token_budget(source):
                    raise ValueError(f"{source.name} train token count too small after splitting: {actual}")
    return train_tokens


def verify(spec_path: Path, out: Path) -> dict:
    receipt = json.loads((out / "verified.json").read_text())
    if receipt["spec_sha256"] != sha256(spec_path):
        raise ValueError("mixture spec differs from the verified corpus")
    spec = MixtureSpec.load(str(spec_path))
    check_eval_hashes(spec, receipt.get("eval_sha256"))
    for name in OUTPUTS:
        if sha256(out / name) != receipt["sha256"].get(name):
            raise ValueError(f"{name}: checksum mismatch")
    if receipt["train_tokens"] != check_packed(spec, out):
        raise ValueError("verified train token count disagrees with packed corpus")
    return receipt


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("probe", "build", "verify"))
    parser.add_argument("--spec", type=Path, default=Path(DEFAULT_SPEC))
    parser.add_argument("--out_dir", type=Path, default=Path("datasets/mixture_v3"))
    parser.add_argument("--source_workers", type=int, choices=(1, 2, 3), default=1,
                        help="Concurrent source pulls. Use the same value on resume.")
    args = parser.parse_args(argv)
    out, spec_path = args.out_dir, args.spec
    spec = MixtureSpec.load(str(spec_path))
    if len({s.name for s in spec.sources}) != len(spec.sources):
        parser.error("source names must be unique")
    # Keep prepare in a separate process to preserve its pyarrow exit handling.
    prepare = [sys.executable, "-m", "datatools.prepare", str(spec_path)]
    if args.action == "probe":
        subprocess.run([*prepare, "--probe", "3"], check=True)
        return

    marker = out / "verified.json"
    if args.action == "verify" or marker.exists():
        receipt = verify(spec_path, out)
        if args.action == "build" and receipt["eval_sha256"] != eval_inputs(spec):
            raise ValueError("eval inputs changed, build into a new --out_dir")
    else:
        spec_hash, eval_hashes = sha256(spec_path), eval_inputs(spec)
        subprocess.run([*prepare, "--probe", "3"], check=True)
        if args.source_workers > 1:
            parallel_pull(spec, out, prepare, args.source_workers)
        subprocess.run([*prepare, "--out_dir", str(out), "--progress_every", "15000", "--require_full"], check=True)
        lock = lock_out_dir(str(out))
        if lock is None:
            raise RuntimeError(f"another process is writing {out}")
        with lock:
            check_manifest(spec, json.loads((out / "manifest.json").read_text()))
            tokens = pack(spec, out)
            if spec_hash != sha256(spec_path) or eval_hashes != eval_inputs(spec):
                raise ValueError("mixture or eval inputs changed during build")
            receipt = {
                "spec_sha256": spec_hash,
                "eval_sha256": eval_hashes,
                "train_tokens": tokens,
                "sha256": {name: sha256(out / name) for name in OUTPUTS},
            }
            write_json_atomic(str(marker), receipt)
    print(f"{out}: verified {receipt['train_tokens']:,} packed train tokens")


if __name__ == "__main__":
    main()
