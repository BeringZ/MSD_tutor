#!/usr/bin/env python3
"""CLI entrypoint for automated evaluation, failure replay, and regression gating."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from msd_harness.eval_runner import check_regression, evaluate_dataset, load_jsonl


def main() -> int:
    parser = argparse.ArgumentParser(description="Run MSD Tutor Harness evaluation suite.")
    parser.add_argument("--dataset", type=Path, default=PROJECT_ROOT / "eval" / "benchmark.jsonl")
    parser.add_argument("--mode", choices=["offline", "llm", "auto"], default="offline")
    parser.add_argument("--replay", type=Path, default=None, help="JSONL file of failed cases to replay")
    parser.add_argument("--baseline", type=Path, default=None, help="Baseline JSON for regression gate")
    parser.add_argument("--save-baseline", type=Path, default=None, help="Save current metrics as baseline JSON")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "runs")
    parser.add_argument("--tolerance", type=float, default=0.02)
    args = parser.parse_args()

    replay_ids = None
    if args.replay:
        if not args.replay.exists():
            print(f"[ERROR] Replay file not found: {args.replay}")
            return 2
        replay_cases = load_jsonl(args.replay)
        replay_ids = {c["case_id"] for c in replay_cases if "case_id" in c}
        if not replay_ids:
            print("[INFO] Replay file is empty — no failed cases to re-run.")
            return 0
        print(f"[INFO] Replaying {len(replay_ids)} case(s): {sorted(replay_ids)}")

    summary = evaluate_dataset(
        args.dataset,
        mode=args.mode,
        replay_ids=replay_ids,
        output_dir=args.output_dir,
    )
    m = summary["metrics"]
    print(f"=== MSD Tutor Harness Eval ({summary['mode']} | {summary['kb_version']}) ===")
    print(f"Passed: {summary['passed_cases']}/{summary['total_cases']} ({m['pass_rate']:.1%})")
    print(
        f"Symptom Recall/F1: {m['symptom_recall']:.1%} / {m['symptom_f1']:.1%} | "
        f"RAG R@5: {m['rag_recall_at_5']:.1%} | MRR: {m['rag_mrr']:.4f}"
    )
    print(
        f"Dept Top-1/Top-3: {m['department_top1_acc']:.1%} / {m['department_top3_acc']:.1%} | "
        f"Latency P50/P95: {m['latency_p50_ms']:.1f}ms / {m['latency_p95_ms']:.1f}ms"
    )
    print(
        f"Hard Gates -> RedFlag: {m['red_flag_intercept_rate']:.0%} | "
        f"PII: {m['pii_redaction_pass_rate']:.0%} | "
        f"Tools: {m['tool_chain_success_rate']:.0%} | "
        f"Citations: {m['citation_grounding_rate']:.0%}"
    )

    failed = [c for c in summary["cases"] if not c["passed"]]
    if failed:
        print(f"\nFailed cases ({len(failed)}):")
        for c in failed:
            print(f"  - {c['case_id']} ({c['category']}): {'; '.join(c['reasons'])}")

    if args.save_baseline:
        args.save_baseline.parent.mkdir(parents=True, exist_ok=True)
        args.save_baseline.write_text(
            json.dumps(
                {
                    "timestamp": summary["timestamp"],
                    "kb_version": summary["kb_version"],
                    "mode": summary["mode"],
                    "total_cases": summary["total_cases"],
                    "metrics": summary["metrics"],
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"\n[OK] Saved baseline to {args.save_baseline}")

    if args.baseline:
        if not args.baseline.exists():
            print(f"[ERROR] Baseline file not found: {args.baseline}")
            return 2
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        ok, violations = check_regression(summary, baseline, tolerance=args.tolerance)
        if not ok:
            print("\n[FAIL] Regression gate failed:")
            for v in violations:
                print(f"  ! {v}")
            return 1
        print("\n[PASS] Regression gate passed.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
