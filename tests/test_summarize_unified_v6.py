"""Unit tests for unified Phase 1–4 metric aggregator and verl log parser."""
from __future__ import annotations

from pathlib import Path

from scripts.summarize_unified_v6 import paired_bootstrap_ci, parse_verl_log


def test_paired_bootstrap_ci_positive_shift():
    a = [0.20, 0.25, 0.30, 0.22, 0.28, 0.24] * 10
    b = [x + 0.05 for x in a]
    lo, hi = paired_bootstrap_ci(a, b, n_boot=500, seed=1)
    assert abs(lo - 0.05) < 1e-6 and abs(hi - 0.05) < 1e-6


def test_parse_verl_log_extracts_timings_and_val_metrics(tmp_path: Path):
    log_file = tmp_path / "verl_sample.log"
    log_file.write_text(
        "\n".join([
            "step:1 - timing_s/step:12.0 - timing_s/gen:4.0 - timing_s/update_actor:5.0 - perf/mfu/actor:0.25 - actor/perf/max_memory_allocated_gb:9.5",
            "step:2 - timing_s/step:8.0 - timing_s/gen:2.5 - timing_s/update_actor:3.5 - perf/mfu/actor:0.31 - actor/perf/max_memory_allocated_gb:9.8",
            "step:3 - timing_s/step:7.6 - timing_s/gen:2.1 - timing_s/update_actor:3.3 - perf/mfu/actor:0.32 - actor/perf/max_memory_allocated_gb:9.7",
            "step:4 - timing_s/step:7.8 - timing_s/gen:2.3 - timing_s/update_actor:3.5 - perf/mfu/actor:0.30 - actor/perf/max_memory_allocated_gb:9.8 - val-core/whetstone_pyfunc_compose/acc/mean@1:np.float64(0.9556) - val-aux/whetstone_pyfunc_compose/is_functional/mean@1:np.float64(0.3222)",
        ]),
        encoding="utf-8",
    )
    res = parse_verl_log(log_file)
    assert res["num_steps"] == 4
    assert res["steady_step_s"] == 7.7
    assert res["steady_actor_mfu"] == 0.31
    assert res["max_mem_gb"] == 9.8
    assert len(res["val_records"]) == 1
    assert res["val_records"][0]["val-core/whetstone_pyfunc_compose/acc/mean@1"] == 0.9556
