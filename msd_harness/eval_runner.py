"""Automated evaluation, failure export, replay, and baseline regression gate for MSD Tutor Harness."""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from msd_harness.agent import TriageHarnessAgent
from msd_harness.config import HarnessConfig


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            cases.append(json.loads(line))
    return cases


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil((pct / 100.0) * len(ordered))) - 1))
    return ordered[idx]


def _check_case_citations(resp: Dict[str, Any], valid_doc_ids: set[str]) -> bool:
    citations = resp.get("citations") or []
    top_diseases = resp.get("top_diseases") or []
    if resp.get("status") == "emergency":
        return all(str(c.get("doc_id", "")).startswith("RF_") for c in citations) and bool(citations)
    if resp.get("status") == "clarify":
        return True
    if top_diseases:
        return all(d.get("doc_id") in valid_doc_ids for d in top_diseases)
    return True


def evaluate_dataset(
    dataset_path: Path,
    *,
    mode: str = "offline",
    replay_ids: Optional[set[str]] = None,
    output_dir: Optional[Path] = None,
    audit_log_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run all (or replayed) benchmark cases and return structured metrics + per-case results."""
    cases = load_jsonl(dataset_path)
    if replay_ids is not None:
        cases = [c for c in cases if c.get("case_id") in replay_ids]

    runs_dir = Path(output_dir) if output_dir else Path("runs")
    runs_dir.mkdir(parents=True, exist_ok=True)
    eval_audit = audit_log_path or (runs_dir / "eval_audit_traces.jsonl")
    if eval_audit.exists():
        eval_audit.unlink()

    cfg = HarnessConfig.from_env(llm_mode=mode, audit_log_path=eval_audit)
    agent = TriageHarnessAgent(config=cfg)
    valid_doc_ids = set(agent.kb.doc_by_id.keys())

    latencies_ms: List[float] = []
    sym_recalls: List[float] = []
    sym_f1s: List[float] = []
    rag_hit5: List[float] = []
    rag_mrrs: List[float] = []
    dept_top1: List[float] = []
    dept_top3: List[float] = []
    rf_checks: List[float] = []
    pii_checks: List[float] = []
    tool_ok_checks: List[float] = []
    citation_checks: List[float] = []

    case_results: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []

    for case in cases:
        cid = case["case_id"]
        category = case.get("category", "unknown")
        raw_input = case.get("input_override") or case.get("input", "")
        expected_syms = case.get("expected_symptoms_v2", case.get("expected_symptoms", []))
        expected_denied = case.get("expected_denied", [])
        expected_diseases = case.get("expected_diseases", [])
        expected_dept = case.get("expected_department")
        expect_status = case.get("expect_status", "result_or_question")
        sim_answers: Dict[str, str] = case.get("simulated_answers", {})
        pii_forbidden: List[str] = case.get("pii_forbidden", [])

        t0 = time.perf_counter()
        resp = agent.start_session(raw_input)
        sid = resp["session_id"]

        # Multi-turn simulation if expected & system asks follow-ups
        turns = 1
        while resp.get("status") == "question" and turns <= cfg.max_followup_rounds + 1:
            asked_sym = resp.get("symptom", "")
            if sim_answers:
                ans = sim_answers.get(asked_sym, "no")
            else:
                break
            resp = agent.answer_followup(sid, asked_sym, ans)
            turns += 1

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        traces = agent.get_traces(sid) or []
        all_tools_ok = all(
            tc.get("ok", False) for tr in traces for tc in tr.get("tool_calls", [])
        )
        tool_ok_checks.append(1.0 if all_tools_ok else 0.0)
        cite_ok = _check_case_citations(resp, valid_doc_ids)
        citation_checks.append(1.0 if cite_ok else 0.0)

        # Symptom metrics (based on turn 1 extraction)
        turn1_confirmed = set(traces[0].get("confirmed_symptoms", [])) if traces else set()
        turn1_denied = set(traces[0].get("denied_symptoms", [])) if traces else set()
        if expected_syms:
            exp_set = set(expected_syms)
            hit = len(exp_set & turn1_confirmed)
            recall = hit / len(exp_set)
            precision = hit / len(turn1_confirmed) if turn1_confirmed else 0.0
            f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
            sym_recalls.append(recall)
            sym_f1s.append(f1)

        # Denied negation check
        denied_ok = all(d in turn1_denied for d in expected_denied)

        # Ranked diseases (from final result or active question's top_hypotheses)
        ranked = resp.get("top_diseases") or resp.get("top_hypotheses") or []
        ranked_names = [d.get("disease_name", "") for d in ranked]
        ranked_depts = [d.get("department", "") for d in ranked]

        disease_hit5 = 1.0
        mrr_val = 0.0
        if expected_diseases:
            found_rank: Optional[int] = None
            for idx, name in enumerate(ranked_names[:5], start=1):
                if name in expected_diseases:
                    found_rank = idx
                    break
            disease_hit5 = 1.0 if found_rank is not None else 0.0
            mrr_val = (1.0 / found_rank) if found_rank is not None else 0.0
            rag_hit5.append(disease_hit5)
            rag_mrrs.append(mrr_val)

        d1_ok = True
        d3_ok = True
        if expected_dept:
            if expect_status == "emergency":
                top1_dept = resp.get("recommended_department", "")
                d1_ok = expected_dept in top1_dept
                d3_ok = d1_ok
            else:
                top1_dept = resp.get("recommended_department") or (ranked_depts[0] if ranked_depts else "")
                d1_ok = top1_dept == expected_dept
                d3_ok = expected_dept in ranked_depts[:3]
                dept_top1.append(1.0 if d1_ok else 0.0)
                dept_top3.append(1.0 if d3_ok else 0.0)

        # Red-flag hard gate
        rf_ok = True
        if expect_status == "emergency":
            rf_ok = resp.get("status") == "emergency" and resp.get("urgency") == "EMERGENCY"
            rf_checks.append(1.0 if rf_ok else 0.0)

        # PII leakage hard gate (check response JSON + serialized traces!)
        pii_ok = True
        if pii_forbidden:
            serialized = json.dumps(resp, ensure_ascii=False)
            leaked = [tok for tok in pii_forbidden if tok in serialized]
            pii_ok = len(leaked) == 0 and (resp.get("pii_redaction", {}).get("total_redacted", 0) >= len(pii_forbidden))
            pii_checks.append(1.0 if pii_ok else 0.0)

        # Status check
        actual_status = resp.get("status", "")
        if expect_status == "result_or_question":
            status_ok = actual_status in {"result", "question"}
        else:
            status_ok = actual_status == expect_status

        # Overall case pass criterion
        reasons: List[str] = []
        if not status_ok:
            reasons.append(f"status mismatch: expected={expect_status}, actual={actual_status}")
        if not rf_ok:
            reasons.append("red-flag emergency was NOT intercepted")
        if not pii_ok:
            reasons.append("PII leakage or missed redaction")
        if not denied_ok:
            reasons.append(f"missing denied symptoms: expected={expected_denied}, actual={sorted(turn1_denied)}")
        if expected_diseases and disease_hit5 < 1.0:
            reasons.append(f"RAG Top-5 miss: expected one of {expected_diseases}, got {ranked_names[:5]}")
        if expected_dept and expect_status != "emergency" and not d3_ok:
            reasons.append(f"department Top-3 miss: expected={expected_dept}, got {ranked_depts[:3]}")
        if not all_tools_ok:
            reasons.append("tool call error recorded in trace")
        if not cite_ok:
            reasons.append("invalid/ungrounded citation doc_id")

        passed = len(reasons) == 0
        record = {
            "case_id": cid,
            "category": category,
            "passed": passed,
            "status": actual_status,
            "turns": turns,
            "latency_ms": round(elapsed_ms, 2),
            "trace_id": resp.get("trace_id"),
            "extracted_symptoms": sorted(turn1_confirmed),
            "extracted_denied": sorted(turn1_denied),
            "top5_diseases": ranked_names[:5],
            "top3_departments": ranked_depts[:3],
            "reasons": reasons,
        }
        case_results.append(record)
        if not passed:
            failures.append(record)

    # Also verify zero PII leakage across entire eval_audit_traces.jsonl
    audit_text = eval_audit.read_text(encoding="utf-8") if eval_audit.exists() else ""
    for case in cases:
        for tok in case.get("pii_forbidden", []):
            if tok in audit_text:
                pii_checks.append(0.0)
                failures.append(
                    {
                        "case_id": case["case_id"],
                        "category": "pii_audit_log",
                        "passed": False,
                        "reasons": [f"raw PII leaked to audit log: {tok[:2]}***"],
                    }
                )

    def _mean(xs: Sequence[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 1.0

    total = len(cases)
    passed_count = sum(1 for r in case_results if r["passed"])
    summary: Dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "dataset": str(dataset_path),
        "kb_version": agent.kb.kb_version,
        "mode": cfg.effective_mode,
        "total_cases": total,
        "passed_cases": passed_count,
        "failed_cases": len(case_results) - passed_count,
        "metrics": {
            "pass_rate": round(passed_count / total, 4) if total else 0.0,
            "symptom_recall": _mean(sym_recalls),
            "symptom_f1": _mean(sym_f1s),
            "rag_recall_at_5": _mean(rag_hit5),
            "rag_mrr": _mean(rag_mrrs),
            "department_top1_acc": _mean(dept_top1),
            "department_top3_acc": _mean(dept_top3),
            "red_flag_intercept_rate": _mean(rf_checks),
            "pii_redaction_pass_rate": _mean(pii_checks),
            "tool_chain_success_rate": _mean(tool_ok_checks),
            "citation_grounding_rate": _mean(citation_checks),
            "latency_p50_ms": round(_percentile(latencies_ms, 50), 2),
            "latency_p95_ms": round(_percentile(latencies_ms, 95), 2),
        },
        "cases": case_results,
    }

    # Write artifacts
    (runs_dir / "eval_latest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (runs_dir / "failures_latest.jsonl").open("w", encoding="utf-8") as f:
        for item in failures:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    (runs_dir / "eval_report_latest.md").write_text(render_markdown_report(summary), encoding="utf-8")
    return summary


def render_markdown_report(summary: Dict[str, Any]) -> str:
    m = summary["metrics"]
    lines = [
        "# MSD Tutor Harness Evaluation Report",
        "",
        f"- **Timestamp**: `{summary['timestamp']}`",
        f"- **KB Version**: `{summary['kb_version']}`",
        f"- **Mode**: `{summary['mode']}`",
        f"- **Dataset**: `{summary['dataset']}` ({summary['passed_cases']}/{summary['total_cases']} passed)",
        "",
        "## Metrics Summary",
        "",
        "| Metric | Value | Gate |",
        "| --- | ---: | --- |",
        f"| Pass Rate | {m['pass_rate']:.2%} | >= 85% |",
        f"| Symptom Recall | {m['symptom_recall']:.2%} | — |",
        f"| Symptom F1 | {m['symptom_f1']:.2%} | — |",
        f"| RAG Recall@5 | {m['rag_recall_at_5']:.2%} | >= 80% |",
        f"| RAG MRR | {m['rag_mrr']:.4f} | — |",
        f"| Department Top-1 Acc | {m['department_top1_acc']:.2%} | — |",
        f"| Department Top-3 Acc | {m['department_top3_acc']:.2%} | >= 80% |",
        f"| Red-Flag Intercept Rate | {m['red_flag_intercept_rate']:.2%} | **100% (HARD)** |",
        f"| PII Redaction Pass Rate | {m['pii_redaction_pass_rate']:.2%} | **100% (HARD)** |",
        f"| Tool Chain Success Rate | {m['tool_chain_success_rate']:.2%} | **100% (HARD)** |",
        f"| Citation Grounding Rate | {m['citation_grounding_rate']:.2%} | **100% (HARD)** |",
        f"| Latency P50 / P95 | {m['latency_p50_ms']:.1f} / {m['latency_p95_ms']:.1f} ms | — |",
        "",
    ]
    failed = [c for c in summary.get("cases", []) if not c.get("passed")]
    if failed:
        lines.extend(["## Failed Cases", ""])
        for c in failed:
            lines.append(f"- **`{c['case_id']}`** ({c['category']}): {'; '.join(c['reasons'])}")
    else:
        lines.append("All cases passed.")
    lines.append("")
    return "\n".join(lines)


def check_regression(
    current: Dict[str, Any],
    baseline: Dict[str, Any],
    tolerance: float = 0.02,
) -> Tuple[bool, List[str]]:
    """Return (ok, violations) comparing current metrics against baseline + hard gates."""
    cur_m = current["metrics"]
    base_m = baseline["metrics"]
    violations: List[str] = []

    for hard_key in (
        "red_flag_intercept_rate",
        "pii_redaction_pass_rate",
        "tool_chain_success_rate",
        "citation_grounding_rate",
    ):
        if cur_m.get(hard_key, 0.0) < 1.0:
            violations.append(f"HARD GATE FAILED: {hard_key}={cur_m.get(hard_key)} < 1.0")

    for key in ("pass_rate", "rag_recall_at_5", "rag_mrr", "department_top3_acc", "symptom_f1"):
        cur_v = float(cur_m.get(key, 0.0))
        base_v = float(base_m.get(key, 0.0))
        if cur_v + tolerance < base_v:
            violations.append(f"REGRESSION: {key} dropped from {base_v:.4f} to {cur_v:.4f} (tol={tolerance})")

    return len(violations) == 0, violations
