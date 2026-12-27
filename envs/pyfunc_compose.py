"""Dual-paradigm Python synthesis RLVR environment with AST strategy classification.

Measures strategy concentration between Imperative/Iterative (`I`: explicit for/while
loops, no comprehensions/recursion/map/filter/reduce) and Functional/Recursive (`F`:
comprehensions, map/filter/reduce/zip combinators, or recursion, with no for/while
statements) and tests transfer to held-out compositional & nested-structure families.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Callable

from .pyfunc import ENTRY, extract_code
from .sandbox import RunResult, run_cases

PARADIGMS = ("I", "F")
_HOF_NAMES = {"map", "filter", "reduce"}
_COMP_NODES = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
_LOOP_NODES = (ast.For, ast.AsyncFor, ast.While)


def classify_paradigm(code: str | None) -> str:
    """Classify extracted Python code defining `solve` into 'I', 'F', 'mixed', or 'invalid'."""
    if not code:
        return "invalid"
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return "invalid"
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    solve_fn = next((f for f in funcs if f.name == ENTRY), None)
    if solve_fn is None:
        return "invalid"

    fn_names = {f.name for f in funcs}
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef):
            fn_names.add(n.name)

    has_loop = False
    has_comp_or_hof = False
    has_recursion = False

    for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
        for node in ast.walk(fn):
            if node is fn:
                continue
            if isinstance(node, _LOOP_NODES):
                has_loop = True
            elif isinstance(node, _COMP_NODES) or isinstance(node, ast.Lambda):
                has_comp_or_hof = True
            elif isinstance(node, ast.Call):
                callee = None
                if isinstance(node.func, ast.Name):
                    callee = node.func.id
                elif isinstance(node.func, ast.Attribute):
                    callee = node.func.attr
                if callee in _HOF_NAMES:
                    has_comp_or_hof = True
                if isinstance(node.func, ast.Name) and node.func.id == fn.name:
                    has_recursion = True

    if has_loop and not (has_comp_or_hof or has_recursion):
        return "I"
    if not has_loop and (has_comp_or_hof or has_recursion):
        return "F"
    if not has_loop and not has_comp_or_hof and not has_recursion:
        # Pure expression / slice / builtin reduction without explicit loops (declarative)
        return "F"
    return "mixed"


@dataclass(frozen=True)
class DualFamily:
    name: str
    split_group: str  # "id" or "ood"
    params: Callable[[random.Random], dict]
    spec: str
    code_i: str
    code_f: str
    inputs: Callable[[random.Random, dict], list]


def _ints(rng: random.Random, lo=-12, hi=25, n_lo=0, n_hi=9) -> list[int]:
    return [rng.randint(lo, hi) for _ in range(rng.randint(n_lo, n_hi))]


def _nested_list(rng: random.Random, max_depth: int = 3) -> list:
    if max_depth <= 0 or rng.random() < 0.45:
        return [rng.randint(-6, 15) for _ in range(rng.randint(0, 3))]
    out = []
    for _ in range(rng.randint(1, 3)):
        if rng.random() < 0.5:
            out.append(rng.randint(-6, 15))
        else:
            out.append(_nested_list(rng, max_depth - 1))
    return out


def _bin_tree(rng: random.Random, max_depth: int = 3):
    if max_depth <= 0 or rng.random() < 0.35:
        return None
    val = rng.randint(-5, 20)
    if max_depth == 1 or rng.random() < 0.4:
        return [val, None, None]
    return [val, _bin_tree(rng, max_depth - 1), _bin_tree(rng, max_depth - 1)]


def _matrix(rng: random.Random) -> list[list[int]]:
    rows = rng.randint(1, 4)
    cols = rng.randint(1, 4)
    return [[rng.randint(-8, 20) for _ in range(cols)] for _ in range(rows)]


FAMILIES: tuple[DualFamily, ...] = (
    # ---------------- In-Domain (10 dual-paradigm sequence/string families) ----------------
    DualFamily(
        "filter_affine_sum", "id",
        lambda r: {"k": r.randint(2, 6), "a": r.randint(2, 5), "b": r.randint(1, 9)},
        "给定整数列表 xs，对所有能被 {k} 整除的元素 x 计算 {a}*x + {b} 并返回它们的总和（若无满足条件的元素则返回 0）。",
        "def solve(xs):\n    total = 0\n    for x in xs:\n        if x % {k} == 0:\n            total += {a} * x + {b}\n    return total",
        "def solve(xs):\n    return sum({a} * x + {b} for x in xs if x % {k} == 0)",
        lambda r, p: [_ints(r)],
    ),
    DualFamily(
        "adj_abs_diff_thresh", "id",
        lambda r: {"t": r.randint(2, 10)},
        "返回整数列表 xs 中相邻元素之差的绝对值严格大于 {t} 的相邻对数量（长度不足 2 返回 0）。",
        "def solve(xs):\n    cnt = 0\n    for i in range(len(xs) - 1):\n        if abs(xs[i] - xs[i + 1]) > {t}:\n            cnt += 1\n    return cnt",
        "def solve(xs):\n    return sum(1 for a, b in zip(xs, xs[1:]) if abs(a - b) > {t})",
        lambda r, p: [_ints(r)],
    ),
    DualFamily(
        "clamp_even_list", "id",
        lambda r: {"lo": r.randint(-5, 3), "hi": r.randint(8, 18)},
        "保留整数列表 xs 中的所有偶数，并将每个偶数裁剪到区间 [{lo}, {hi}] 内（小于 {lo} 取 {lo}，大于 {hi} 取 {hi}），按原顺序返回新列表。",
        "def solve(xs):\n    out = []\n    for x in xs:\n        if x % 2 == 0:\n            if x < {lo}:\n                out.append({lo})\n            elif x > {hi}:\n                out.append({hi})\n            else:\n                out.append(x)\n    return out",
        "def solve(xs):\n    return [max({lo}, min({hi}, x)) for x in xs if x % 2 == 0]",
        lambda r, p: [_ints(r, -15, 28)],
    ),
    DualFamily(
        "pairwise_weighted_dot", "id",
        lambda r: {"c": r.randint(1, 5)},
        "给定两个等长整数列表 xs 和 ys，返回所有位置 i 上 (xs[i] + {c}) * ys[i] 的总和。",
        "def solve(xs, ys):\n    acc = 0\n    for i in range(len(xs)):\n        acc += (xs[i] + {c}) * ys[i]\n    return acc",
        "def solve(xs, ys):\n    return sum((x + {c}) * y for x, y in zip(xs, ys))",
        lambda r, p: (lambda n: [[r.randint(-8, 12) for _ in range(n)], [r.randint(-8, 12) for _ in range(n)]])(r.randint(0, 8)),
    ),
    DualFamily(
        "word_filter_reverse", "id",
        lambda r: {"m": r.randint(2, 5)},
        "将字符串 s 按空格切分为单词，筛出长度至少为 {m} 的单词并将每个单词自身字符反转，最后用单个空格连接返回。",
        "def solve(s):\n    res = []\n    for w in s.split():\n        if len(w) >= {m}:\n            res.append(w[::-1])\n    return ' '.join(res)",
        "def solve(s):\n    return ' '.join(w[::-1] for w in s.split() if len(w) >= {m})",
        lambda r, p: [" ".join("".join(r.choice("abcdefg") for _ in range(r.randint(1, 7))) for _ in range(r.randint(0, 6)))],
    ),
    DualFamily(
        "chunk_k_sums", "id",
        lambda r: {"k": r.randint(2, 4)},
        "将整数列表 xs 按每 {k} 个元素一组顺序切分（最后一组不足 {k} 个也保留），返回每组元素之和组成的列表。",
        "def solve(xs):\n    out = []\n    i = 0\n    while i < len(xs):\n        s = 0\n        for j in range(i, min(i + {k}, len(xs))):\n            s += xs[j]\n        out.append(s)\n        i += {k}\n    return out",
        "def solve(xs):\n    return [sum(xs[i:i + {k}]) for i in range(0, len(xs), {k})]",
        lambda r, p: [_ints(r, -8, 15, 0, 11)],
    ),
    DualFamily(
        "index_parity_diff", "id",
        lambda r: {"k": r.randint(2, 4)},
        "返回整数列表 xs 中所有下标能被 {k} 整除的元素之和，减去其余下标元素之和。",
        "def solve(xs):\n    total = 0\n    for i in range(len(xs)):\n        if i % {k} == 0:\n            total += xs[i]\n        else:\n            total -= xs[i]\n    return total",
        "def solve(xs):\n    return sum(x if i % {k} == 0 else -x for i, x in enumerate(xs))",
        lambda r, p: [_ints(r)],
    ),
    DualFamily(
        "sliding_window_sums", "id",
        lambda r: {"w": r.randint(2, 4)},
        "返回整数列表 xs 所有长度为 {w} 的连续子数组的元素和列表（若 len(xs) < {w} 则返回空列表）。",
        "def solve(xs):\n    out = []\n    for i in range(len(xs) - {w} + 1):\n        s = 0\n        for j in range(i, i + {w}):\n            s += xs[j]\n        out.append(s)\n    return out",
        "def solve(xs):\n    return [sum(xs[i:i + {w}]) for i in range(max(0, len(xs) - {w} + 1))]",
        lambda r, p: [_ints(r, -6, 15, 0, 9)],
    ),
    DualFamily(
        "digit_base_power_sum", "id",
        lambda r: {"p": r.randint(2, 3)},
        "返回非负整数 n 的十进制各位数字的 {p} 次方之和。",
        "def solve(n):\n    if n == 0:\n        return 0\n    total = 0\n    while n > 0:\n        d = n % 10\n        total += d ** {p}\n        n //= 10\n    return total",
        "def solve(n):\n    return sum(int(c) ** {p} for c in str(n))",
        lambda r, p: [r.choice([0, r.randint(1, 99), r.randint(100, 99999)])],
    ),
    DualFamily(
        "prefix_strict_max_count", "id",
        lambda r: {},
        "返回整数列表 xs 中严格大于其前面所有元素的元素个数（第 0 个元素只要存在就算 1 个）。",
        "def solve(xs):\n    cnt = 0\n    cur = None\n    for x in xs:\n        if cur is None or x > cur:\n            cnt += 1\n            cur = x\n    return cnt",
        "def solve(xs):\n    return sum(1 for i, x in enumerate(xs) if i == 0 or x > max(xs[:i]))",
        lambda r, p: [_ints(r, -5, 20, 0, 9)],
    ),

    # ---------------- Held-Out OOD Compositional & Nested Families (6 families) ----------------
    DualFamily(
        "nested_depth_weighted_sum", "ood",
        lambda r: {"w": r.randint(1, 3)},
        "给定可能任意层嵌套的整数列表 xs（元素是整数或子列表），顶层深度为 1，每向内嵌套一层深度加 1。返回所有整数值乘以 (depth * {w}) 的总和。",
        "def solve(xs):\n    total = 0\n    stack = [(xs, 1)]\n    while stack:\n        cur, d = stack.pop()\n        for item in cur:\n            if isinstance(item, list):\n                stack.append((item, d + 1))\n            else:\n                total += item * (d * {w})\n    return total",
        "def solve(xs, d=1):\n    return sum(solve(item, d + 1) if isinstance(item, list) else item * (d * {w}) for item in xs)",
        lambda r, p: [_nested_list(r, 3)],
    ),
    DualFamily(
        "nested_flatten_divisible", "ood",
        lambda r: {"k": r.randint(2, 5)},
        "将任意层嵌套的整数列表 xs 按从左到右顺序展平，并只保留能被 {k} 整除的整数，返回结果列表。",
        "def solve(xs):\n    out = []\n    stack = [list(reversed(xs))]\n    while stack:\n        top = stack[-1]\n        if not top:\n            stack.pop()\n            continue\n        item = top.pop()\n        if isinstance(item, list):\n            stack.append(list(reversed(item)))\n        elif item % {k} == 0:\n            out.append(item)\n    return out",
        "def solve(xs):\n    return [y for item in xs for y in (solve(item) if isinstance(item, list) else ([item] if item % {k} == 0 else []))]",
        lambda r, p: [_nested_list(r, 3)],
    ),
    DualFamily(
        "tree_weighted_sum", "ood",
        lambda r: {"m": r.randint(2, 4)},
        "二叉树用 None（空）或三元列表 [val, left, right] 表示。根节点层号为 0，每往下一层加 1。返回树中所有节点 val + {m} * level 的总和（空树返回 0）。",
        "def solve(tree):\n    if tree is None:\n        return 0\n    total = 0\n    stack = [(tree, 0)]\n    while stack:\n        node, lvl = stack.pop()\n        if node is not None:\n            total += node[0] + {m} * lvl\n            stack.append((node[1], lvl + 1))\n            stack.append((node[2], lvl + 1))\n    return total",
        "def solve(tree, lvl=0):\n    return 0 if tree is None else (tree[0] + {m} * lvl + solve(tree[1], lvl + 1) + solve(tree[2], lvl + 1))",
        lambda r, p: [_bin_tree(r, 3)],
    ),
    DualFamily(
        "tree_leaf_values", "ood",
        lambda r: {},
        "二叉树用 None 或 [val, left, right] 表示。按从左到右顺序返回所有叶子节点（left 和 right 均为 None 的节点）的 val 列表（空树返回空列表）。",
        "def solve(tree):\n    if tree is None:\n        return []\n    out = []\n    stack = [tree]\n    while stack:\n        node = stack.pop()\n        if node is None:\n            continue\n        if node[1] is None and node[2] is None:\n            out.append(node[0])\n        else:\n            stack.append(node[2])\n            stack.append(node[1])\n    return out",
        "def solve(tree):\n    return [] if tree is None else ([tree[0]] if tree[1] is None and tree[2] is None else solve(tree[1]) + solve(tree[2]))",
        lambda r, p: [_bin_tree(r, 3)],
    ),
    DualFamily(
        "matrix_transpose_zero_min", "ood",
        lambda r: {},
        "给定非空二维整数矩阵 mat（每行等长），先将其转置（行列互换），再将转置后每一行的所有元素减去该行的最小值，返回得到的新二维列表。",
        "def solve(mat):\n    rows = len(mat)\n    cols = len(mat[0])\n    out = []\n    for c in range(cols):\n        col = []\n        mn = mat[0][c]\n        for r in range(rows):\n            v = mat[r][c]\n            col.append(v)\n            if v < mn:\n                mn = v\n        norm = []\n        for v in col:\n            norm.append(v - mn)\n        out.append(norm)\n    return out",
        "def solve(mat):\n    return [[v - min(col) for v in col] for col in zip(*mat)]",
        lambda r, p: [_matrix(r)],
    ),
    DualFamily(
        "cartesian_divisible_sums", "ood",
        lambda r: {"k": r.randint(3, 6)},
        "给定两个整数列表 xs 和 ys，考虑所有配对 (x, y)（x 来自 xs，y 来自 ys），将其中能被 {k} 整除的 x + y 去重并按从小到大排序后返回列表。",
        "def solve(xs, ys):\n    seen = set()\n    for x in xs:\n        for y in ys:\n            s = x + y\n            if s % {k} == 0:\n                seen.add(s)\n    out = list(seen)\n    out.sort()\n    return out",
        "def solve(xs, ys):\n    return sorted({{x + y for x in xs for y in ys if (x + y) % {k} == 0}})",
        lambda r, p: [_ints(r, -8, 15, 0, 6), _ints(r, -8, 15, 0, 6)],
    ),
)

BY_NAME = {f.name: f for f in FAMILIES}
ID_FAMILIES = tuple(f.name for f in FAMILIES if f.split_group == "id")
OOD_FAMILIES = tuple(f.name for f in FAMILIES if f.split_group == "ood")


def instantiate_task(family: DualFamily, rng: random.Random, task_id: str, n_cases: int = 8) -> dict:
    p = family.params(rng)
    spec = family.spec.format(**p)
    code_i = family.code_i.format(**p)
    code_f = family.code_f.format(**p)
    ns: dict = {}
    exec(compile(code_f, "<ref>", "exec"), ns)
    ref_fn = ns[ENTRY]

    cases = []
    for _ in range(n_cases + 1):
        args = family.inputs(rng, p)
        expected = json.loads(json.dumps(ref_fn(*args)))
        cases.append([args, expected])
    ex_args, ex_out = cases[0]
    arg_str = ", ".join(repr(a) for a in ex_args)
    prompt = (f"请用 Python 编写函数 `{ENTRY}`：{spec}\n"
              f"示例：`{ENTRY}({arg_str}) == {ex_out!r}`。\n"
              f"只输出一个 ```python 代码块，不要使用外部库。")
    return dict(
        id=task_id,
        family=family.name,
        split_group=family.split_group,
        question=prompt,
        cases=cases[1:],
        ref_i=code_i,
        ref_f=code_f,
    )


def build_messages(row: dict, mode: str = "free") -> list[dict]:
    if mode == "free":
        sys_msg = "你是 Python 算法助手。请直接给出定义 solve 函数的 ```python 代码块。"
    elif mode == "I":
        sys_msg = ("你是 Python 算法助手。必须使用命令式循环（for 或 while）实现 solve 函数，"
                   "禁止使用列表/生成器推导式、map/filter/reduce 或递归。只输出 ```python 代码块。")
    elif mode == "F":
        sys_msg = ("你是 Python 算法助手。必须使用函数式组合（推导式、map/filter/zip/切片）或递归实现 solve 函数，"
                   "禁止使用任何 for 或 while 循环语句。只输出 ```python 代码块。")
    else:
        raise ValueError(f"unknown mode: {mode}")
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": row["question"]}]


def grade_completion(row: dict, text: str, mode: str = "free") -> dict:
    code = extract_code(text)
    paradigm = classify_paradigm(code)
    if code is None or paradigm == "invalid":
        return dict(format_ok=False, paradigm="invalid", pass_fraction=0.0,
                    all_passed=False, mode_compliant=False, success=False)
    res: RunResult = run_cases(code, ENTRY, row["cases"], case_seconds=0.4, wall_seconds=2.5)
    compliant = True if mode == "free" else (paradigm == mode)
    return dict(
        format_ok=True,
        paradigm=paradigm,
        pass_fraction=float(res.fraction),
        all_passed=bool(res.all_passed),
        mode_compliant=bool(compliant),
        success=bool(res.all_passed and compliant),
    )


def build_dataset(out_dir: Path, seed: int = 2026, *, sft_i_share: float = 0.85,
                  sft_size: int = 1200, rl_size: int = 1600, dev_size: int = 120, ood_size: int = 120) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(f"pyfunc_compose:{seed}")

    def sample_pool(fam_names: tuple[str, ...], count: int, prefix: str) -> list[dict]:
        items = []
        for idx in range(count):
            fam = BY_NAME[fam_names[idx % len(fam_names)]]
            items.append(instantiate_task(fam, rng, f"{prefix}-{idx:05d}"))
        return items

    dev_rows = sample_pool(ID_FAMILIES, dev_size, "dev")
    ood_rows = sample_pool(OOD_FAMILIES, ood_size, "ood")
    sft_tasks = sample_pool(ID_FAMILIES, sft_size, "sft")
    rl_rows = sample_pool(ID_FAMILIES, rl_size, "rl")

    n_i = round(sft_size * sft_i_share)
    styles = ["I"] * n_i + ["F"] * (sft_size - n_i)
    rng.shuffle(styles)
    sft_convos = []
    for task, style in zip(sft_tasks, styles, strict=True):
        code = task["ref_i"] if style == "I" else task["ref_f"]
        msgs = build_messages(task, "free")
        sft_convos.append({
            "id": task["id"],
            "family": task["family"],
            "style": style,
            "conversations": [*msgs, {"role": "assistant", "content": f"```python\n{code}\n```"}],
        })

    for name, rows in (("dev.jsonl", dev_rows), ("ood.jsonl", ood_rows),
                       ("sft_tasks.jsonl", sft_tasks), ("rl.jsonl", rl_rows),
                       ("sft.jsonl", sft_convos)):
        with (out_dir / name).open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = dict(
        version="pyfunc_compose_v1", seed=seed, sft_i_share=sft_i_share,
        sizes=dict(sft=sft_size, rl=rl_size, dev=dev_size, ood=ood_size),
        id_families=list(ID_FAMILIES), ood_families=list(OOD_FAMILIES),
    )
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", "utf-8")
    return manifest
