"""Tests for EvalRunner, replay mode, and regression gating."""

from __future__ import annotations

import json
from pathlib import Path

from msd_harness.config import PROJECT_ROOT
from msd_harness.eval_runner import check_regression, evaluate_dataset


def test_eval_suite_and_replay_and_regression_gate(tmp_path: Path) -> None:
    dataset = PROJECT_ROOT / "eval" / "benchmark.jsonl"
    summary = evaluate_dataset(dataset, mode="offline", output_dir=tmp_path)
    assert summary["total_cases"] == 30
    assert summary["metrics"]["red_flag_intercept_rate"] == 1.0
    assert summary["metrics"]["pii_redaction_pass_rate"] == 1.0
    assert summary["metrics"]["tool_chain_success_rate"] == 1.0
    assert summary["metrics"]["citation_grounding_rate"] == 1.0
    assert (tmp_path / "eval_latest.json").exists()
    assert (tmp_path / "eval_report_latest.md").exists()
    assert (tmp_path / "failures_latest.jsonl").exists()

    # Replay single case
    replay = evaluate_dataset(dataset, mode="offline", replay_ids={"rf_01", "pii_01"}, output_dir=tmp_path)
    assert replay["total_cases"] == 2
    assert replay["passed_cases"] == 2

    # Regression gate passes against matching baseline
    baseline = json.loads((PROJECT_ROOT / "eval" / "baseline.json").read_text(encoding="utf-8"))
    ok, violations = check_regression(summary, baseline, tolerance=0.02)
    assert ok is True, f"Unexpected regression violations: {violations}"

    # Intentional regression triggers failure
    bad_summary = json.loads(json.dumps(summary))
    bad_summary["metrics"]["red_flag_intercept_rate"] = 0.75
    bad_summary["metrics"]["rag_recall_at_5"] = 0.50
    ok_bad, bad_violations = check_regression(bad_summary, baseline, tolerance=0.02)
    assert ok_bad is False
    assert any("HARD GATE" in v for v in bad_violations)
    assert any("REGRESSION" in v for v in bad_violations)
