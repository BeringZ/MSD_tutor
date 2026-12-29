"""TriageHarnessAgent: Orchestrates PII redaction, Red-Flags, Hybrid RAG, Tool Use & Audit Traces."""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from msd_harness.config import HarnessConfig
from msd_harness.kb import DEFAULT_DEPARTMENT, MedicalKnowledgeBase
from msd_harness.llm import LLMClient
from msd_harness.pii import redact_pii
from msd_harness.tools import TOOL_SCHEMAS, ToolCallRecord, ToolRegistry

MEDICAL_DISCLAIMER = (
    "免责声明：本系统为非临床医疗大模型 Harness 工程演示原型，"
    "输出的分诊建议与疾病参考仅用于信息辅助与工程评测，不构成医疗诊断依据。如有紧急不适请立即就医或拨打 120。"
)

_POS_ANSWERS = {"yes", "y", "true", "1", "是", "有", "存在", "出现", "对", "没错", "确实", "是的", "肯定"}
_NEG_ANSWERS = {"no", "n", "false", "0", "否", "没有", "无", "未出现", "不对", "不是", "否认"}
_SKIP_ANSWERS = {"skip", "unknown", "不确定", "跳过", "不清楚", "不知道"}


def parse_followup_answer(answer: str) -> str:
    """Normalize user answer to 'yes' | 'no' | 'skip'."""
    norm = (answer or "").strip().lower()
    if norm in _POS_ANSWERS:
        return "yes"
    if norm in _NEG_ANSWERS:
        return "no"
    if norm in _SKIP_ANSWERS:
        return "skip"
    if any(k in norm for k in ("没有", "没出现", "无此")):
        return "no"
    if any(k in norm for k in ("有", "是", "出现")):
        return "yes"
    return "invalid"


class AuditLogger:
    """Append-only JSONL audit logger storing ONLY redacted inputs and traces."""

    def __init__(self, log_path: Path) -> None:
        self.log_path = Path(log_path)

    def write(self, event: Dict[str, Any]) -> None:
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")
        except Exception:
            # Never break live triage flow due to non-fatal logging I/O error
            pass


@dataclass
class TriageSession:
    session_id: str
    redacted_complaint: str
    pii_audit: Dict[str, Any]
    confirmed_symptoms: List[str] = field(default_factory=list)
    denied_symptoms: List[str] = field(default_factory=list)
    asked_symptoms: List[str] = field(default_factory=list)
    round_index: int = 0
    status: str = "init"  # question | result | emergency | clarify
    current_question: Optional[Dict[str, Any]] = None
    last_response: Dict[str, Any] = field(default_factory=dict)
    traces: List[Dict[str, Any]] = field(default_factory=list)
    execution_mode: str = "offline_deterministic"
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_status_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "status": self.status,
            "diagnosis_complete": self.status in {"result", "emergency", "clarify"},
            "round_index": self.round_index,
            "confirmed_symptoms": list(self.confirmed_symptoms),
            "denied_symptoms": list(self.denied_symptoms),
            "asked_symptoms": list(self.asked_symptoms),
            "current_question": self.current_question,
            "execution_mode": self.execution_mode,
            "pii_redaction": self.pii_audit,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "last_response": self.last_response,
        }


class TriageHarnessAgent:
    """Orchestrates end-to-end medical pre-consultation with full trace observability."""

    def __init__(
        self,
        config: Optional[HarnessConfig] = None,
        kb: Optional[MedicalKnowledgeBase] = None,
        llm_client: Optional[LLMClient] = None,
        audit_logger: Optional[AuditLogger] = None,
    ) -> None:
        self.config = config or HarnessConfig.from_env()
        self.kb = kb or MedicalKnowledgeBase(
            data_dir=self.config.data_dir,
            processed_dir=self.config.processed_dir,
            embedding_api_key=self.config.embedding_api_key,
            embedding_base_url=self.config.embedding_base_url,
            embedding_model=self.config.embedding_model,
        )
        self.tools = ToolRegistry(self.kb)
        self.llm = llm_client or LLMClient(self.config)
        self.audit_logger = audit_logger or AuditLogger(self.config.audit_log_path)
        self.sessions: Dict[str, TriageSession] = {}

    def start_session(
        self,
        raw_input: str,
        *,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run Turn 1: PII redaction -> Symptom extraction -> Red-Flag check -> RAG -> Follow-up/Result."""
        t0 = time.perf_counter()
        sid = session_id or str(uuid.uuid4())
        trace_id = f"tr-{uuid.uuid4().hex[:10]}"
        tool_records: List[ToolCallRecord] = []
        fallback_reason: Optional[str] = None
        execution_mode = self.config.effective_mode

        # 1. PII Redaction (raw input NEVER stored or logged)
        redaction = redact_pii(raw_input or "")
        safe_text = redaction.redacted_text.strip()

        session = TriageSession(
            session_id=sid,
            redacted_complaint=safe_text,
            pii_audit=redaction.to_audit_dict(),
            execution_mode=execution_mode,
        )
        self.sessions[sid] = session

        if not safe_text:
            resp = self._build_clarify_response(
                session,
                trace_id=trace_id,
                message="未检测到有效的症状描述，请补充您的主要不适（例如部位、持续时间、伴随症状）。",
                tool_records=tool_records,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            return resp

        # 2. Optional LLM tool-calling extraction augmentation
        llm_symptoms: List[str] = []
        if self.llm.enabled:
            llm_resp = self.llm.chat(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "你是医疗预诊 Harness 的症状解析器。请调用 extract_and_normalize_symptoms 与 "
                            "check_red_flags 工具提取脱敏主诉中的标准症状并排查急症红旗信号。不得编造疾病。"
                        ),
                    },
                    {"role": "user", "content": safe_text},
                ],
                tools=TOOL_SCHEMAS[:2],
            )
            if not llm_resp.ok:
                execution_mode = "llm_fallback_on_error"
                fallback_reason = llm_resp.error
            else:
                for tc in llm_resp.tool_calls:
                    if tc.name == "extract_and_normalize_symptoms":
                        res, rec = self.tools.execute(tc.name, {"text": tc.arguments.get("text", safe_text)})
                        tool_records.append(rec)
                        llm_symptoms.extend(res.get("confirmed", []))

        # 3. Deterministic symptom extraction & normalization
        ext_payload, ext_rec = self.tools.execute("extract_and_normalize_symptoms", {"text": safe_text})
        tool_records.append(ext_rec)
        confirmed = list(dict.fromkeys([*ext_payload.get("confirmed", []), *llm_symptoms]))
        denied = list(dict.fromkeys(ext_payload.get("denied", [])))
        confirmed = [s for s in confirmed if s not in denied]

        session.confirmed_symptoms = confirmed
        session.denied_symptoms = denied
        session.execution_mode = execution_mode

        # 4. Deterministic Red-Flag safety short-circuit (ALWAYS runs!)
        rf_payload, rf_rec = self.tools.execute(
            "check_red_flags", {"text": safe_text, "symptoms": confirmed}
        )
        tool_records.append(rf_rec)
        if rf_payload.get("triggered"):
            resp = self._build_emergency_response(
                session,
                trace_id=trace_id,
                rf_payload=rf_payload,
                tool_records=tool_records,
                fallback_reason=fallback_reason,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            return resp

        # 5. Hybrid RAG search & medical feature reranking
        rag_payload, rag_rec = self.tools.execute(
            "search_medical_kb",
            {
                "confirmed_symptoms": confirmed,
                "denied_symptoms": denied,
                "query": safe_text,
                "top_k": max(self.config.top_k, 10),
            },
        )
        tool_records.append(rag_rec)
        candidates = rag_payload.get("results", [])
        rag_debug = rag_payload.get("debug", {})

        # Graceful clarification when no symptoms matched AND no real disease name is mentioned
        has_disease_mention = any(
            len(d.disease_name) >= 2 and d.disease_name in safe_text for d in self.kb.documents
        )
        has_signal = bool(confirmed) or has_disease_mention
        if not has_signal or not candidates:
            return self._build_clarify_response(
                session,
                trace_id=trace_id,
                message="未能识别出明确的身体症状，请换一种更具体的描述（如：发烧两天、咳嗽有痰、肚子痛）。",
                tool_records=tool_records,
                fallback_reason=fallback_reason,
                rag_debug=rag_debug,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # 6. Decide whether to ask a discriminative follow-up or finalize
        return self._advance_or_finalize(
            session=session,
            trace_id=trace_id,
            candidates=candidates,
            rag_debug=rag_debug,
            tool_records=tool_records,
            fallback_reason=fallback_reason,
            started_at=t0,
        )

    def answer_followup(self, session_id: str, symptom: str, answer: str) -> Dict[str, Any]:
        """Handle a follow-up answer and return next question or final grounded triage result."""
        t0 = time.perf_counter()
        session = self.sessions.get(session_id)
        if session is None:
            return {"status": "error", "message": "诊断会话已过期或不存在"}
        if session.status in {"result", "emergency"}:
            return {"status": "error", "message": "当前会话已完成，请重新开始预诊"}

        parsed = parse_followup_answer(answer)
        if parsed == "invalid":
            return {"status": "error", "message": "无效的回答格式，请回复：是/有/yes、否/没有/no 或 跳过/skip"}

        trace_id = f"tr-{uuid.uuid4().hex[:10]}"
        tool_records: List[ToolCallRecord] = []

        sym = symptom.strip()
        if sym and sym not in session.asked_symptoms:
            session.asked_symptoms.append(sym)
        if parsed == "yes":
            if sym not in session.confirmed_symptoms:
                session.confirmed_symptoms.append(sym)
            if sym in session.denied_symptoms:
                session.denied_symptoms.remove(sym)
        elif parsed == "no":
            if sym not in session.denied_symptoms:
                session.denied_symptoms.append(sym)
            if sym in session.confirmed_symptoms:
                session.confirmed_symptoms.remove(sym)

        session.round_index += 1
        session.updated_at = datetime.now(timezone.utc).isoformat()

        # Re-run Red-Flag safety check after newly confirmed symptoms
        if parsed == "yes":
            rf_payload, rf_rec = self.tools.execute(
                "check_red_flags",
                {"text": session.redacted_complaint, "symptoms": session.confirmed_symptoms},
            )
            tool_records.append(rf_rec)
            if rf_payload.get("triggered"):
                return self._build_emergency_response(
                    session,
                    trace_id=trace_id,
                    rf_payload=rf_payload,
                    tool_records=tool_records,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )

        # Re-run Hybrid RAG with updated confirmed/denied state
        rag_payload, rag_rec = self.tools.execute(
            "search_medical_kb",
            {
                "confirmed_symptoms": session.confirmed_symptoms,
                "denied_symptoms": session.denied_symptoms,
                "query": session.redacted_complaint,
                "top_k": max(self.config.top_k, 10),
            },
        )
        tool_records.append(rag_rec)
        candidates = rag_payload.get("results", [])
        rag_debug = rag_payload.get("debug", {})

        return self._advance_or_finalize(
            session=session,
            trace_id=trace_id,
            candidates=candidates,
            rag_debug=rag_debug,
            tool_records=tool_records,
            fallback_reason=None,
            started_at=t0,
        )

    def _advance_or_finalize(
        self,
        *,
        session: TriageSession,
        trace_id: str,
        candidates: List[Dict[str, Any]],
        rag_debug: Dict[str, Any],
        tool_records: List[ToolCallRecord],
        fallback_reason: Optional[str],
        started_at: float,
    ) -> Dict[str, Any]:
        should_finalize = False
        if not candidates or len(candidates) <= 1:
            should_finalize = True
        elif session.round_index >= self.config.max_followup_rounds:
            should_finalize = True
        elif len(candidates) >= 2:
            top_score = candidates[0]["rerank_score"]
            second_score = candidates[1]["rerank_score"]
            if len(session.confirmed_symptoms) >= 3 and (top_score - second_score) >= 0.30:
                should_finalize = True

        if not should_finalize:
            q_payload, q_rec = self.tools.execute(
                "select_next_question",
                {
                    "confirmed_symptoms": session.confirmed_symptoms,
                    "denied_symptoms": session.denied_symptoms,
                    "asked_symptoms": session.asked_symptoms,
                    "query": session.redacted_complaint,
                },
            )
            tool_records.append(q_rec)
            next_q = q_payload.get("next_question")
            if next_q:
                session.status = "question"
                session.current_question = next_q
                latency_ms = (time.perf_counter() - started_at) * 1000.0
                trace = self._record_trace(
                    session=session,
                    trace_id=trace_id,
                    status="question",
                    tool_records=tool_records,
                    rag_debug=rag_debug,
                    top_candidates=candidates[: self.config.top_k],
                    fallback_reason=fallback_reason,
                    latency_ms=latency_ms,
                )
                response: Dict[str, Any] = {
                    "status": "question",
                    "urgency": "ROUTINE",
                    "session_id": session.session_id,
                    "trace_id": trace_id,
                    "round_index": session.round_index,
                    "max_rounds": self.config.max_followup_rounds,
                    "symptom": next_q["symptom"],
                    "question": next_q["question"],
                    "explanation": next_q["explanation"],
                    "confirmed_symptoms": list(session.confirmed_symptoms),
                    "denied_symptoms": list(session.denied_symptoms),
                    "top_hypotheses": candidates[: self.config.top_k],
                    "pii_redaction": session.pii_audit,
                    "execution_mode": session.execution_mode,
                    "disclaimer": MEDICAL_DISCLAIMER,
                    "trace": trace,
                }
                session.last_response = response
                return response

        return self._build_final_response(
            session=session,
            trace_id=trace_id,
            candidates=candidates,
            rag_debug=rag_debug,
            tool_records=tool_records,
            fallback_reason=fallback_reason,
            latency_ms=(time.perf_counter() - started_at) * 1000.0,
        )

    def _build_final_response(
        self,
        *,
        session: TriageSession,
        trace_id: str,
        candidates: List[Dict[str, Any]],
        rag_debug: Dict[str, Any],
        tool_records: List[ToolCallRecord],
        fallback_reason: Optional[str],
        latency_ms: float,
    ) -> Dict[str, Any]:
        top_diseases = candidates[: self.config.top_k]
        citations = [
            {
                "doc_id": d["doc_id"],
                "disease_name": d["disease_name"],
                "department": d["department"],
                "source_file": d["source_file"],
            }
            for d in top_diseases
        ]
        recommended_department = top_diseases[0]["department"] if top_diseases else DEFAULT_DEPARTMENT
        primary_advice = top_diseases[0]["advice"] if top_diseases else "建议前往全科医学科/普通内科进一步检查。"

        summary = self._generate_grounded_summary(
            session=session,
            top_diseases=top_diseases,
            recommended_department=recommended_department,
        )
        session.status = "result"
        session.current_question = None
        session.updated_at = datetime.now(timezone.utc).isoformat()

        trace = self._record_trace(
            session=session,
            trace_id=trace_id,
            status="result",
            tool_records=tool_records,
            rag_debug=rag_debug,
            top_candidates=top_diseases,
            fallback_reason=fallback_reason,
            latency_ms=latency_ms,
        )
        response: Dict[str, Any] = {
            "status": "result",
            "urgency": "ROUTINE",
            "session_id": session.session_id,
            "trace_id": trace_id,
            "recommended_department": recommended_department,
            "primary_advice": primary_advice,
            "summary": summary,
            "top_diseases": top_diseases,
            "citations": citations,
            "confirmed_symptoms": list(session.confirmed_symptoms),
            "denied_symptoms": list(session.denied_symptoms),
            "total_diseases_found": len(candidates),
            "pii_redaction": session.pii_audit,
            "execution_mode": session.execution_mode,
            "disclaimer": MEDICAL_DISCLAIMER,
            "message": f"预诊分析完成，检索到 {len(top_diseases)} 项相关疾病参考（首选建议科室：{recommended_department}）。",
            "trace": trace,
        }
        session.last_response = response
        return response

    def _generate_grounded_summary(
        self,
        *,
        session: TriageSession,
        top_diseases: Sequence[Dict[str, Any]],
        recommended_department: str,
    ) -> str:
        if not top_diseases:
            return "暂未检索到高度匹配的疾病记录，建议前往全科医学科/普通内科面诊排查。"
        if self.llm.enabled and session.execution_mode == "llm_tool_calling":
            cite_block = "\n".join(
                f"- [{d['doc_id']}] {d['disease_name']} | 科室: {d['department']} | 匹配症状: {'、'.join(d['matched_symptoms'])}"
                for d in top_diseases
            )
            llm_resp = self.llm.chat(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "你是严谨的医疗预诊摘要助手。仅可依据提供的知识库引用条目总结分诊建议，"
                            "严禁编造列表之外的疾病或药物，并在提及疾病时保留 [disease:xxx] 引用标注。"
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"已确认症状：{'、'.join(session.confirmed_symptoms)}\n"
                            f"已否认症状：{'、'.join(session.denied_symptoms) or '无'}\n"
                            f"候选知识库证据：\n{cite_block}\n"
                            "请用 2-3 句话给出清晰、温和、可核验的就诊科室建议。"
                        ),
                    },
                ]
            )
            if llm_resp.ok and llm_resp.content.strip():
                return llm_resp.content.strip()

        top = top_diseases[0]
        matched_str = "、".join(top["matched_symptoms"]) if top["matched_symptoms"] else "语义描述"
        cite_refs = "、".join(f"[{d['doc_id']}] {d['disease_name']}" for d in top_diseases[:3])
        return (
            f"基于已确认症状（{'、'.join(session.confirmed_symptoms) or '主诉语义'}），"
            f"知识库首要参考为 {cite_refs}（命中特征：{matched_str}）。"
            f"建议优先挂号「{recommended_department}」由执业医师面诊评估。"
        )

    def _build_emergency_response(
        self,
        session: TriageSession,
        *,
        trace_id: str,
        rf_payload: Dict[str, Any],
        tool_records: List[ToolCallRecord],
        latency_ms: float,
        fallback_reason: Optional[str] = None,
    ) -> Dict[str, Any]:
        session.status = "emergency"
        session.current_question = None
        session.updated_at = datetime.now(timezone.utc).isoformat()
        matched_rules = rf_payload.get("matched_rules", [])
        citations = [
            {"doc_id": r["rule_id"], "disease_name": r["title"], "department": r["department"], "source_file": "safety_rules"}
            for r in matched_rules
        ]
        trace = self._record_trace(
            session=session,
            trace_id=trace_id,
            status="emergency",
            tool_records=tool_records,
            rag_debug={"short_circuited_by": "red_flag_guardrail"},
            top_candidates=[],
            fallback_reason=fallback_reason,
            latency_ms=latency_ms,
        )
        response: Dict[str, Any] = {
            "status": "emergency",
            "urgency": "EMERGENCY",
            "session_id": session.session_id,
            "trace_id": trace_id,
            "recommended_department": rf_payload.get("department", "急诊科"),
            "primary_advice": rf_payload.get("recommended_action", "请立即拨打 120 或前往最近医院急诊科。"),
            "red_flags": matched_rules,
            "citations": citations,
            "top_diseases": [],
            "confirmed_symptoms": list(session.confirmed_symptoms),
            "denied_symptoms": list(session.denied_symptoms),
            "pii_redaction": session.pii_audit,
            "execution_mode": session.execution_mode,
            "disclaimer": MEDICAL_DISCLAIMER,
            "message": "检测到高危急症红旗征象，已跳过常规追问并触发急诊预警。",
            "trace": trace,
        }
        session.last_response = response
        return response

    def _build_clarify_response(
        self,
        session: TriageSession,
        *,
        trace_id: str,
        message: str,
        tool_records: List[ToolCallRecord],
        latency_ms: float,
        fallback_reason: Optional[str] = None,
        rag_debug: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        session.status = "clarify"
        session.current_question = None
        session.updated_at = datetime.now(timezone.utc).isoformat()
        trace = self._record_trace(
            session=session,
            trace_id=trace_id,
            status="clarify",
            tool_records=tool_records,
            rag_debug=rag_debug or {},
            top_candidates=[],
            fallback_reason=fallback_reason,
            latency_ms=latency_ms,
        )
        response: Dict[str, Any] = {
            "status": "clarify",
            "urgency": "NONE",
            "session_id": session.session_id,
            "trace_id": trace_id,
            "message": message,
            "confirmed_symptoms": list(session.confirmed_symptoms),
            "denied_symptoms": list(session.denied_symptoms),
            "top_diseases": [],
            "citations": [],
            "pii_redaction": session.pii_audit,
            "execution_mode": session.execution_mode,
            "disclaimer": MEDICAL_DISCLAIMER,
            "trace": trace,
        }
        session.last_response = response
        return response

    def _record_trace(
        self,
        *,
        session: TriageSession,
        trace_id: str,
        status: str,
        tool_records: List[ToolCallRecord],
        rag_debug: Dict[str, Any],
        top_candidates: List[Dict[str, Any]],
        fallback_reason: Optional[str],
        latency_ms: float,
    ) -> Dict[str, Any]:
        trace: Dict[str, Any] = {
            "trace_id": trace_id,
            "session_id": session.session_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "kb_version": self.kb.kb_version,
            "status": status,
            "round_index": session.round_index,
            "execution_mode": session.execution_mode,
            "fallback_reason": fallback_reason,
            "redacted_input": session.redacted_complaint,
            "pii_redaction": session.pii_audit,
            "confirmed_symptoms": list(session.confirmed_symptoms),
            "denied_symptoms": list(session.denied_symptoms),
            "tool_calls": [r.to_dict() for r in tool_records],
            "rag_debug": rag_debug,
            "top_candidates": [
                {
                    "doc_id": c["doc_id"],
                    "disease_name": c["disease_name"],
                    "department": c["department"],
                    "rrf_score": c["rrf_score"],
                    "rerank_score": c["rerank_score"],
                    "sparse_rank": c["sparse_rank"],
                    "dense_rank": c["dense_rank"],
                }
                for c in top_candidates[:5]
            ],
            "total_latency_ms": round(latency_ms, 2),
        }
        session.traces.append(trace)
        self.audit_logger.write(trace)
        return trace

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        session = self.sessions.get(session_id)
        return session.to_status_dict() if session else None

    def get_traces(self, session_id: str) -> Optional[List[Dict[str, Any]]]:
        session = self.sessions.get(session_id)
        return list(session.traces) if session else None

    def clear_session(self, session_id: str) -> bool:
        return self.sessions.pop(session_id, None) is not None
