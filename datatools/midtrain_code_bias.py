"""Build equal-token controlled Python paradigm mid-training corpora for Whetstone-645M.

Combines three strictly decontaminated components at exact equal token budgets across
three WSD cooldown arms (``bal`` 50I/50F, ``iter_bias`` 90I/10F, ``func_bias`` 10I/90F):

1. **Shared Natural Pretraining Replay (50%)**: Block-strided documents sampled without
   replacement from ``datasets/mixture_v3/train.bin`` across all 7 pretraining sources
   (avoiding 4KB random network page-fault stalls on 63GB memmaps while preserving exact
   global domain proportions).
2. **Real AST-Classified Pretraining Python (35%)**: Pure Imperative (``I``) and pure
   Functional/Compositional (``F``) Python modules and functions mined from
   ``datasets/mixture_v3/sources/code.jsonl`` (Stack V2 Edu), decontaminated against
   ``envs/pyfunc_compose.py`` and code benchmarks, mixed in each arm's paradigm ratio.
3. **General Bilingual Algorithmic Python Primitives (15%)**: Disjoint general CS
   data-structure primitives (run-length encoding, hash frequencies, intervals, 2D
   diagonals/borders, N-ary/JSON dictionaries, subsequence matching — strictly disjoint
   from ``solve`` and all 16 ID/OOD families of ``envs/pyfunc_compose.py``) pairing
   Chinese problem specifications with AST-verified ``I`` or ``F`` Python functions in
   each arm's exact paradigm ratio.
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import warnings

import numpy as np

from envs.pyfunc import ENTRY
from envs.pyfunc_compose import FAMILIES
from plan_tasks import sha256
from .records import write_jsonl
from .skill_intervention import interleave
from .tokenize_corpus import (
    DOC_TEMPLATE,
    check_tokenizer,
    encode_records,
    load_token_meta,
    token_paths,
    write_token_corpus,
)

VERSION = "midtrain_code_bias_v1"
ARMS = {
    "bal": (5, 5),        # 50% I / 50% F
    "iter_bias": (9, 1),  # 90% I / 10% F
    "func_bias": (1, 9),  # 10% I / 90% F
}

_HOF_NAMES = {"map", "filter", "reduce"}
_COMP_NODES = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
_LOOP_NODES = (ast.For, ast.AsyncFor, ast.While)
_BLOCKED_IDENTIFIERS = frozenset({
    ENTRY,
    *(f.name for f in FAMILIES),
    "HumanEval",
    "check_candidate",
})
_BLOCKED_SUBSTRINGS = (
    "def solve(",
    "HumanEval/",
    "请用 Python 编写函数 `solve`",
)


def classify_function_node(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> str | None:
    """Return 'I' (pure loop-based), 'F' (pure comprehension/HOF/recursive), or None."""
    if fn.name in _BLOCKED_IDENTIFIERS:
        return "blocked"
    has_loop = False
    has_func = False
    for node in ast.walk(fn):
        if node is fn:
            continue
        if isinstance(node, _LOOP_NODES):
            has_loop = True
        elif isinstance(node, _COMP_NODES) or isinstance(node, ast.Lambda):
            has_func = True
        elif isinstance(node, ast.Call):
            callee = None
            if isinstance(node.func, ast.Name):
                callee = node.func.id
            elif isinstance(node.func, ast.Attribute):
                callee = node.func.attr
            if callee in _HOF_NAMES:
                has_func = True
            if isinstance(node.func, ast.Name) and node.func.id == fn.name:
                has_func = True
    if has_loop and not has_func:
        return "I"
    if has_func and not has_loop:
        return "F"
    return None


def extract_paradigm_units(text: str, max_chars: int = 12_000) -> tuple[dict, list[tuple[str, str]]]:
    """Parse a raw Python file and extract decontaminated pure-'I' or pure-'F' code units."""
    stats = dict(parsed=0, blocked=0, pure_i_doc=0, pure_f_doc=0, pure_i_fns=0, pure_f_fns=0)
    if not text or "def " not in text or len(text) > 120_000:
        return stats, []
    if any(marker in text for marker in _BLOCKED_SUBSTRINGS):
        stats["blocked"] = 1
        return stats, []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        try:
            tree = ast.parse(text)
        except Exception:
            return stats, []

    funcs = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    if not funcs:
        return stats, []

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in _BLOCKED_IDENTIFIERS:
            stats["blocked"] = 1
            return stats, []

    stats["parsed"] = 1
    fn_labels: list[tuple[ast.AST, str]] = []
    for fn in funcs:
        label = classify_function_node(fn)
        if label == "blocked":
            stats["blocked"] = 1
            return stats, []
        if label == "I":
            stats["pure_i_fns"] += 1
            fn_labels.append((fn, "I"))
        elif label == "F":
            stats["pure_f_fns"] += 1
            fn_labels.append((fn, "F"))

    units: list[tuple[str, str]] = []
    has_i = stats["pure_i_fns"] > 0
    has_f = stats["pure_f_fns"] > 0

    if has_i and not has_f and len(text) <= max_chars:
        stats["pure_i_doc"] = 1
        units.append(("I", text.strip()))
    elif has_f and not has_i and len(text) <= max_chars:
        stats["pure_f_doc"] = 1
        units.append(("F", text.strip()))
    else:
        lines = text.splitlines()
        import_header = [
            ln for ln in lines[:25]
            if (ln.startswith("import ") or ln.startswith("from ")) and len(ln) < 100
        ][:6]
        prefix = ("\n".join(import_header) + "\n\n") if import_header else ""
        for fn, label in fn_labels:
            seg = ast.get_source_segment(text, fn)
            if seg and 40 <= len(seg) <= max_chars:
                snippet = (prefix + seg).strip() if len(seg) >= 160 else seg.strip()
                units.append((label, snippet))
    return stats, units


def build_general_bilingual_primitives(seed: int = 2026, per_template: int = 600) -> dict[str, list[str]]:
    """Build general Chinese-to-Python algorithmic primitives strictly disjoint from pyfunc_compose.

    Covers general CS primitives (frequency maps, run-length encoding, interval merging,
    matrix diagonals/row-max, recursive nested-dict/record aggregation, set operations,
    string camel/snake conversion, prefix balance) using distinct non-`solve` function names.
    Every generated snippet is AST-verified to be strictly pure 'I' or pure 'F'.
    """
    rng = random.Random(f"bilingual_algo:{seed}")
    fn_aliases = (
        "compute", "transform", "process", "evaluate_data",
        "extract_result", "run_task", "calc_metric", "build_output",
    )

    templates = [
        # 1. Threshold frequency count
        (
            lambda r: {"fn": r.choice(fn_aliases), "t": r.randint(2, 4), "m": r.randint(1, 5)},
            "给定整数列表 nums，统计出现次数至少为 {t} 次的不同整数，返回这些整数乘以 {m} 后从小到大排序的列表。",
            "def {fn}(nums):\n    counts = {{}}\n    for v in nums:\n        counts[v] = counts.get(v, 0) + 1\n    res = []\n    for k in counts:\n        if counts[k] >= {t}:\n            res.append(k * {m})\n    res.sort()\n    return res",
            "def {fn}(nums):\n    return sorted([k * {m} for k in set(nums) if nums.count(k) >= {t}])",
        ),
        # 2. 2D Matrix main diagonal & row max sum
        (
            lambda r: {"fn": r.choice(fn_aliases), "bias": r.randint(1, 9)},
            "给定非空二维整数网格 grid（每行非空），返回每一行的最大值加上 {bias} 后的总和。",
            "def {fn}(grid):\n    acc = 0\n    for row in grid:\n        hi = row[0]\n        for val in row:\n            if val > hi:\n                hi = val\n        acc += hi + {bias}\n    return acc",
            "def {fn}(grid):\n    return sum(max(row) + {bias} for row in grid)",
        ),
        # 3. 2D Column-wise range (max - min) via zip vs nested loops
        (
            lambda r: {"fn": r.choice(fn_aliases), "scale": r.randint(1, 4)},
            "给定非空等宽二维整数表 table，按列计算每列的最大值减最小值并乘以 {scale}，按列顺序返回结果列表。",
            "def {fn}(table):\n    h = len(table)\n    w = len(table[0])\n    out = []\n    for c in range(w):\n        lo = table[0][c]\n        hi = table[0][c]\n        for r in range(h):\n            v = table[r][c]\n            if v < lo:\n                lo = v\n            if v > hi:\n                hi = v\n        out.append((hi - lo) * {scale})\n    return out",
            "def {fn}(table):\n    return [(max(col) - min(col)) * {scale} for col in zip(*table)]",
        ),
        # 4. Nested dictionary / JSON numeric value aggregation (stack vs recursion)
        (
            lambda r: {"fn": r.choice(fn_aliases), "low": r.randint(-3, 5)},
            "给定可能多层嵌套的字典 data（字典的值可以是整数或子字典），返回其中所有严格大于 {low} 的整数值之和。",
            "def {fn}(data):\n    total = 0\n    todo = [data]\n    while todo:\n        cur = todo.pop()\n        for v in cur.values():\n            if isinstance(v, dict):\n                todo.append(v)\n            elif v > {low}:\n                total += v\n    return total",
            "def {fn}(data):\n    return sum({fn}(v) if isinstance(v, dict) else (v if v > {low} else 0) for v in data.values())",
        ),
        # 5. Nested tuple/record max nesting depth (stack vs recursion)
        (
            lambda r: {"fn": r.choice(fn_aliases), "base": r.randint(0, 1)},
            "给定由整数和子元组构成的嵌套元组结构 node（即 node 是整数或 tuple），整数深度记为 {base}，每包含一层 tuple 深度加 1（空元组深度为 {base}+1），返回最大深度。",
            "def {fn}(node):\n    if not isinstance(node, tuple):\n        return {base}\n    best = {base} + 1\n    stack = [(node, {base} + 1)]\n    while stack:\n        cur, d = stack.pop()\n        if d > best:\n            best = d\n        for sub in cur:\n            if isinstance(sub, tuple):\n                stack.append((sub, d + 1))\n    return best",
            "def {fn}(node):\n    return {base} if not isinstance(node, tuple) else ({base} + 1 if not node else 1 + max({fn}(sub) for sub in node))",
        ),
        # 6. N-ary folder node [label, children_list] collect matching labels (stack vs recursion)
        (
            lambda r: {"fn": r.choice(fn_aliases), "mod": r.randint(2, 5)},
            "多叉节点用 None 或二元列表 [val, children] 表示（其中 children 是子节点列表）。按前序遍历顺序返回所有满足 val % {mod} == 0 的节点 val 列表（空节点返回空列表）。",
            "def {fn}(root):\n    if root is None:\n        return []\n    res = []\n    stack = [root]\n    while stack:\n        cur = stack.pop()\n        if cur is None:\n            continue\n        if cur[0] % {mod} == 0:\n            res.append(cur[0])\n        children = cur[1]\n        idx = len(children) - 1\n        while idx >= 0:\n            stack.append(children[idx])\n            idx -= 1\n    return res",
            "def {fn}(root):\n    return [] if root is None else (([root[0]] if root[0] % {mod} == 0 else []) + [x for ch in root[1] for x in {fn}(ch)])",
        ),
        # 7. Symmetric set difference & linear transform on two sequences
        (
            lambda r: {"fn": r.choice(fn_aliases), "a": r.randint(2, 4), "b": r.randint(1, 7)},
            "给定两个整数列表 left 和 right，找出只出现在其中一个列表中（不同时出现在两个列表中）的所有整数 x，计算 {a}*x - {b} 并去重升序返回。",
            "def {fn}(left, right):\n    s1 = set(left)\n    s2 = set(right)\n    out = []\n    for x in s1:\n        if x not in s2:\n            out.append({a} * x - {b})\n    for y in s2:\n        if y not in s1:\n            out.append({a} * y - {b})\n    out.sort()\n    return out",
            "def {fn}(left, right):\n    return sorted({{{a} * x - {b} for x in (set(left) ^ set(right))}})",
        ),
        # 8. String token vowel/character filtering & casing
        (
            lambda r: {"fn": r.choice(fn_aliases), "ch": r.choice(("a", "e", "o", "x")), "k": r.randint(1, 3)},
            "给定由逗号分隔的字符串 text，提取其中包含字符 '{ch}' 且长度大于 {k} 的片段（去除首尾空格后转大写），用分号 ';' 连接返回。",
            "def {fn}(text):\n    parts = []\n    for seg in text.split(','):\n        clean = seg.strip()\n        if '{ch}' in clean and len(clean) > {k}:\n            parts.append(clean.upper())\n    return ';'.join(parts)",
            "def {fn}(text):\n    return ';'.join(seg.strip().upper() for seg in text.split(',') if '{ch}' in seg.strip() and len(seg.strip()) > {k})",
        ),
        # 9. Pairwise All-Pairs product filter over two lists
        (
            lambda r: {"fn": r.choice(fn_aliases), "cap": r.randint(12, 40)},
            "给定两个非负整数列表 a 和 b，统计所有配对 (u, v)（u 来自 a，v 来自 b）中满足 u * v <= {cap} 的配对总数。",
            "def {fn}(a, b):\n    cnt = 0\n    for u in a:\n        for v in b:\n            if u * v <= {cap}:\n                cnt += 1\n    return cnt",
            "def {fn}(a, b):\n    return sum(1 for u in a for v in b if u * v <= {cap})",
        ),
        # 10. Linked chain [head_val, next_node_or_None] polynomial / weighted sum
        (
            lambda r: {"fn": r.choice(fn_aliases), "step": r.randint(1, 4)},
            "单链表用 None（空）或二元列表 [val, nxt] 表示。头节点位置记为 0，往后依次加 1。返回所有节点 val - {step} * pos 的总和（空链表返回 0）。",
            "def {fn}(head):\n    acc = 0\n    pos = 0\n    cur = head\n    while cur is not None:\n        acc += cur[0] - {step} * pos\n        cur = cur[1]\n        pos += 1\n    return acc",
            "def {fn}(head, pos=0):\n    return 0 if head is None else (head[0] - {step} * pos + {fn}(head[1], pos + 1))",
        ),
    ]

    out: dict[str, list[str]] = {"I": [], "F": []}
    for gen_p, spec_t, code_i_t, code_f_t in templates:
        for idx in range(per_template):
            p = gen_p(rng)
            spec = spec_t.format(**p)
            ci = code_i_t.format(**p)
            cf = code_f_t.format(**p)
            for label, code in (("I", ci), ("F", cf)):
                tree = ast.parse(code)
                fn_node = tree.body[0]
                assert isinstance(fn_node, ast.FunctionDef)
                assert classify_function_node(fn_node) == label, f"Expected {label} for {code}"
                if idx % 2 == 0:
                    # ChatML instruction-grounded format (using Whetstone's native v1_32k chat format)
                    doc = (
                        f"system\n你是 Python 算法助手。请直接给出定义目标函数的 ```python 代码块。</s>\n"
                        f"<s>user\n请用 Python 编写函数 `{p['fn']}`：{spec}\n只输出一个 ```python 代码块。</s>\n"
                        f"<s>assistant\n```python\n{code}\n```"
                    )
                else:
                    # Bilingual documented module format
                    doc = f"# 算法说明：{spec}\n{code}\n"
                out[label].append(doc)

    rng.shuffle(out["I"])
    rng.shuffle(out["F"])
    return out


def block_strided_replay(
    train_bin: Path,
    tokenizer,
    seed: int,
    quota: int,
    *,
    docs_per_block: int = 256,
) -> tuple[list[tuple[str, list[int]]], list[dict], dict]:
    """Sample contiguous document blocks across ``train.bin`` without replacement.

    Reading 256-document blocks (~750KB sequential reads) eliminates 4KB random
    page-fault stalls on 60GB+ network-mounted corpora while sampling uniformly
    across the entire globally shuffled 7-source pretraining corpus.
    """
    paths = [Path(p) for p in token_paths(str(train_bin))]
    meta = load_token_meta(str(train_bin))
    check_tokenizer(meta, tokenizer, str(train_bin))
    if meta["doc_template"] != DOC_TEMPLATE or meta["num_tokens"] < quota:
        raise ValueError("need a sufficiently large packed training corpus without replacement")

    offsets = np.memmap(paths[1], dtype=np.uint64, mode="r")
    tokens = np.memmap(train_bin, dtype=meta["dtype"], mode="r")
    num_docs = int(meta["num_docs"])
    block_size = max(1, min(docs_per_block, num_docs))
    n_blocks = max(1, (num_docs + block_size - 1) // block_size)

    block_ids = list(range(n_blocks))
    rng = random.Random(f"block_replay:{seed}")
    rng.shuffle(block_ids)

    docs: list[tuple[str, list[int]]] = []
    audit: list[dict] = []
    rem = quota

    for b_id in block_ids:
        if rem <= 0:
            break
        d_start = b_id * block_size
        d_end = min(num_docs, d_start + block_size)
        tok_lo = int(offsets[d_start])
        tok_hi = int(offsets[d_end])
        # Sequential contiguous read of the whole block into RAM
        chunk = np.asarray(tokens[tok_lo:tok_hi], dtype=np.int64)
        local_offsets = np.asarray(offsets[d_start:d_end + 1] - tok_lo, dtype=np.int64)

        for local_i in range(d_end - d_start):
            if rem <= 0:
                break
            s, e = int(local_offsets[local_i]), int(local_offsets[local_i + 1])
            doc_len = e - s
            if doc_len < 3:
                continue
            take_len = min(rem, doc_len)
            if 0 < rem - take_len < 3:
                take_len = rem - 3
            if take_len < 3:
                continue
            inner = chunk[s + 1 : s + take_len - 1].tolist()
            docs.append(("common", inner))
            if len(audit) < 2000:
                audit.append(dict(doc=d_start + local_i, original=doc_len, kept=take_len))
            rem -= take_len

    if rem != 0:
        raise ValueError(f"failed to fill replay quota; remaining={rem}")
    rng.shuffle(docs)
    info = {
        "train_bin": str(train_bin),
        "num_tokens": meta["num_tokens"],
        "num_docs": num_docs,
        "tokenizer_fingerprint": meta["tokenizer"]["fingerprint"],
    }
    return docs, audit, info


def _process_jsonl_chunk(lines: list[str]) -> tuple[dict, list[tuple[str, str]]]:
    agg = dict(total=len(lines), parsed=0, blocked=0, pure_i_doc=0, pure_f_doc=0, pure_i_fns=0, pure_f_fns=0)
    out: list[tuple[str, str]] = []
    for line in lines:
        try:
            rec = json.loads(line)
        except Exception:
            continue
        txt = rec.get("text", "")
        st, units = extract_paradigm_units(txt)
        for k in ("parsed", "blocked", "pure_i_doc", "pure_f_doc", "pure_i_fns", "pure_f_fns"):
            agg[k] += st[k]
        out.extend(units)
    return agg, out


def _merge_audit(audit: dict, st: dict) -> None:
    audit["docs_scanned"] += st["total"]
    audit["parsed_python_docs"] += st["parsed"]
    audit["blocked_docs"] += st["blocked"]
    audit["pure_i_docs"] += st["pure_i_doc"]
    audit["pure_f_docs"] += st["pure_f_doc"]
    audit["pure_i_fns"] += st["pure_i_fns"]
    audit["pure_f_fns"] += st["pure_f_fns"]


def mine_code_pools(
    code_jsonl: Path,
    tokenizer,
    min_tokens_per_paradigm: int,
    *,
    seed: int = 2026,
    workers: int = 8,
    max_docs: int = 1_500_000,
    chunk_size: int = 4000,
) -> tuple[dict[str, list[list[int]]], dict]:
    """Stream ``code.jsonl`` in parallel until both 'I' and 'F' pools satisfy the token requirement."""
    pools: dict[str, list[list[int]]] = {"I": [], "F": []}
    tok_counts = {"I": 0, "F": 0}
    audit = dict(
        docs_scanned=0, parsed_python_docs=0, blocked_docs=0,
        pure_i_docs=0, pure_f_docs=0, pure_i_fns=0, pure_f_fns=0,
    )

    def consume_units(units: list[tuple[str, str]]) -> None:
        needed = [
            (p, txt) for p, txt in units
            if tok_counts[p] < int(min_tokens_per_paradigm * 1.35)
        ]
        if not needed:
            return
        for p, ids in encode_records(needed, tokenizer):
            if len(ids) < 6:
                continue
            pools[p].append(ids)
            tok_counts[p] += len(ids) + 2

    use_pool = workers > 1 and max_docs >= chunk_size * 2
    with code_jsonl.open("r", encoding="utf-8") as fh:
        if use_pool:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                pending = []
                batch: list[str] = []
                for line in fh:
                    batch.append(line)
                    if len(batch) >= chunk_size:
                        pending.append(ex.submit(_process_jsonl_chunk, batch))
                        batch = []
                    if len(pending) >= workers * 2:
                        st, units = pending.pop(0).result()
                        _merge_audit(audit, st)
                        consume_units(units)
                        if min(tok_counts.values()) >= min_tokens_per_paradigm or audit["docs_scanned"] >= max_docs:
                            break
                if batch and min(tok_counts.values()) < min_tokens_per_paradigm and audit["docs_scanned"] < max_docs:
                    pending.append(ex.submit(_process_jsonl_chunk, batch))
                for fut in pending:
                    if min(tok_counts.values()) >= min_tokens_per_paradigm:
                        fut.cancel()
                        continue
                    st, units = fut.result()
                    _merge_audit(audit, st)
                    consume_units(units)
        else:
            batch = []
            for line in fh:
                batch.append(line)
                if len(batch) >= min(chunk_size, 512):
                    st, units = _process_jsonl_chunk(batch)
                    _merge_audit(audit, st)
                    consume_units(units)
                    batch = []
                    if min(tok_counts.values()) >= min_tokens_per_paradigm or audit["docs_scanned"] >= max_docs:
                        break
            if batch and min(tok_counts.values()) < min_tokens_per_paradigm:
                st, units = _process_jsonl_chunk(batch)
                _merge_audit(audit, st)
                consume_units(units)

    for p in ("I", "F"):
        if not pools[p]:
            raise ValueError(f"failed to mine any {p!r} Python units from {code_jsonl}")
        rng = random.Random(f"midtrain_pool:{seed}:{p}")
        rng.shuffle(pools[p])

    tot_pure_docs = max(1, audit["pure_i_docs"] + audit["pure_f_docs"])
    tot_pure_fns = max(1, audit["pure_i_fns"] + audit["pure_f_fns"])
    audit["natural_i_doc_share"] = round(audit["pure_i_docs"] / tot_pure_docs, 5)
    audit["natural_f_doc_share"] = round(audit["pure_f_docs"] / tot_pure_docs, 5)
    audit["natural_i_fn_share"] = round(audit["pure_i_fns"] / tot_pure_fns, 5)
    audit["natural_f_fn_share"] = round(audit["pure_f_fns"] / tot_pure_fns, 5)
    audit["mined_pool_tokens"] = dict(tok_counts)
    audit["mined_pool_units"] = {k: len(v) for k, v in pools.items()}
    return pools, audit


def fill_token_quota(pool: list[list[int]], label: str, quota: int) -> list[tuple[str, list[int]]]:
    """Fill an exact token quota (including BOS+EOS per doc) from ``pool``."""
    if quota == 0:
        return []
    if quota < 3:
        raise ValueError(f"quota {quota} too small for BOS+token+EOS")
    docs: list[tuple[str, list[int]]] = []
    rem = quota
    idx = 0
    n = len(pool)
    while rem > 0:
        ids = pool[idx % n]
        idx += 1
        cost = len(ids) + 2
        if cost <= rem:
            if 0 < rem - cost < 3:
                keep = rem - 3 - 2
                if keep >= 1:
                    docs.append((label, ids[:keep]))
                    rem -= keep + 2
                continue
            docs.append((label, ids))
            rem -= cost
        else:
            keep = rem - 2
            docs.append((label, ids[:keep]))
            rem = 0
    return docs


def build(
    train_bin: Path,
    code_jsonl: Path,
    out_dir: Path,
    tokenizer,
    *,
    tokenizer_path: str = "tokenizer/v1_32k",
    target_tokens: int = 157_286_400,
    treatment_ratio: float = 0.5,
    bilingual_share_of_treatment: float = 0.30,
    max_seq_len: int = 2049,
    seed: int = 2026,
    workers: int = 8,
    max_docs: int = 800_000,
) -> dict:
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"choose a fresh output directory: {out_dir}")
    if not (0.05 <= treatment_ratio <= 0.9):
        raise ValueError("treatment_ratio must lie in [0.05, 0.9]")
    if not (0.0 <= bilingual_share_of_treatment <= 0.8):
        raise ValueError("bilingual_share_of_treatment must lie in [0.0, 0.8]")

    stride = max_seq_len - 1
    targets = (target_tokens // stride) * stride
    if targets < stride * 4:
        raise ValueError("target_tokens must cover at least 4 training windows")

    extra = (int(round(targets * treatment_ratio)) // 100) * 100
    bilingual_extra = (int(round(extra * bilingual_share_of_treatment)) // 10) * 10
    natural_code_extra = extra - bilingual_extra
    shared = targets + 1 - extra

    common, replay_audit, train_info = block_strided_replay(Path(train_bin), tokenizer, seed, shared)

    # Mine real AST-classified Python from Stack V2 Edu (`code.jsonl`)
    # Target 45% unique pool capacity (allowing <= 2 passes for the 90% dominant paradigm) so mining completes fast
    mine_goal = max(10_000, (natural_code_extra * 9) // 20)
    code_pools, code_audit = mine_code_pools(
        Path(code_jsonl), tokenizer, mine_goal,
        seed=seed, workers=workers, max_docs=max_docs,
    )

    # Build decontaminated bilingual algorithmic primitives pool
    bilingual_pools: dict[str, list[list[int]]] = {"I": [], "F": []}
    if bilingual_extra > 0:
        per_tmpl = max(40, min(1200, bilingual_extra // 1200))
        raw_bi = build_general_bilingual_primitives(seed=seed, per_template=per_tmpl)
        for p_key in ("I", "F"):
            bilingual_pools[p_key] = [
                ids for _, ids in encode_records([(p_key, doc) for doc in raw_bi[p_key]], tokenizer)
                if len(ids) >= 6
            ]

    report = dict(
        version=VERSION,
        seed=seed,
        train_bin=str(train_bin),
        code_jsonl=str(code_jsonl),
        train_info=train_info,
        requested_targets=target_tokens,
        effective_targets=targets,
        windows=targets // stride,
        max_seq_len=max_seq_len,
        common_replay_tokens=shared,
        treatment_total_tokens=extra,
        natural_code_treatment_tokens=natural_code_extra,
        bilingual_algo_treatment_tokens=bilingual_extra,
        natural_code_audit=code_audit,
        arms={},
    )

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out_dir.parent) as tmp:
        stage = Path(tmp) / "midtrain"
        stage.mkdir(parents=True, exist_ok=True)
        write_jsonl(str(stage / "replay_audit.jsonl"), replay_audit)
        for arm, (w_i, w_f) in ARMS.items():
            nat_i = (natural_code_extra * w_i) // (w_i + w_f)
            nat_f = natural_code_extra - nat_i
            bi_i = (bilingual_extra * w_i) // (w_i + w_f)
            bi_f = bilingual_extra - bi_i

            treatment = (
                fill_token_quota(code_pools["I"], "code_imperative", nat_i)
                + fill_token_quota(code_pools["F"], "code_functional", nat_f)
                + fill_token_quota(bilingual_pools["I"], "bilingual_imperative", bi_i)
                + fill_token_quota(bilingual_pools["F"], "bilingual_functional", bi_f)
            )
            random.Random(f"midtrain_arm:{seed}:{arm}").shuffle(treatment)
            stream = interleave(common, treatment, shared, extra)
            meta = write_token_corpus(
                stream, tokenizer, str(stage / arm),
                tokenizer_path=str(tokenizer_path),
                inputs=[{"path": str(train_bin)}, {"path": str(code_jsonl)}],
            )
            if meta["num_tokens"] != targets + 1:
                raise ValueError(f"arm {arm} token mismatch: {meta['num_tokens']} != {targets + 1}")
            report["arms"][arm] = dict(
                num_tokens=meta["num_tokens"],
                num_docs=meta["num_docs"],
                quota_i_tokens=nat_i + bi_i,
                quota_f_tokens=nat_f + bi_f,
                sources=meta["sources"],
            )
        report["sha256"] = {p.name: sha256(p) for p in sorted(stage.iterdir()) if p.is_file()}
        (stage / "manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", "utf-8")
        stage.replace(out_dir)
    return report


def main(argv=None) -> int:
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--train_bin", type=Path, default=Path("datasets/mixture_v3/train.bin"))
    p.add_argument("--code_jsonl", type=Path, default=Path("datasets/mixture_v3/sources/code.jsonl"))
    p.add_argument("--out_dir", type=Path, default=Path("datasets/midtrain_645m_v1"))
    p.add_argument("--tokenizer", default="tokenizer/v1_32k")
    p.add_argument("--target_tokens", type=int, default=157_286_400)
    p.add_argument("--treatment_ratio", type=float, default=0.5)
    p.add_argument("--bilingual_share_of_treatment", type=float, default=0.30)
    p.add_argument("--max_seq_len", type=int, default=2049)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--workers", type=int, default=max(1, min(16, (os.cpu_count() or 4) // 2)))
    p.add_argument("--max_docs", type=int, default=800_000)
    args = p.parse_args(argv)

    tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    rep = build(
        args.train_bin, args.code_jsonl, args.out_dir, tok,
        tokenizer_path=args.tokenizer,
        target_tokens=args.target_tokens,
        treatment_ratio=args.treatment_ratio,
        bilingual_share_of_treatment=args.bilingual_share_of_treatment,
        max_seq_len=args.max_seq_len,
        seed=args.seed,
        workers=args.workers,
        max_docs=args.max_docs,
    )
    print(json.dumps({
        "windows": rep["windows"],
        "effective_targets": rep["effective_targets"],
        "natural_code_audit": rep["natural_code_audit"],
        "arms": {k: v["sources"] for k, v in rep["arms"].items()},
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
