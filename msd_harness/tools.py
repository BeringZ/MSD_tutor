"""Tool registry and OpenAI Function Calling schemas with timed execution."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from msd_harness.kb import MedicalKnowledgeBase
from msd_harness.pii import check_red_flags

TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "check_red_flags",
            "description": "检测患者主诉或症状中是否存在需立即急诊处置的高危红旗征象（如急性胸痛、卒中、大出血、休克等）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "脱敏后的患者主诉文本"},
                    "symptoms": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "已确认的标准症状列表",
                    },
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "extract_and_normalize_symptoms",
            "description": "从患者口语化主诉中抽取并标准化症状术语，区分肯定症状与否定症状。",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "脱敏后的患者主诉文本"},
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_medical_kb",
            "description": "在 412 种疾病的医学知识库中执行混合检索（BM25 + 向量相似度 + RRF 融合 + 医学特征重排序），返回带 doc_id 引用的候选疾病与推荐科室。",
            "parameters": {
                "type": "object",
                "properties": {
                    "confirmed_symptoms": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "已确认的标准症状",
                    },
                    "denied_symptoms": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "已否认的标准症状",
                    },
                    "query": {"type": "string", "description": "脱敏后的查询文本"},
                    "top_k": {"type": "integer", "description": "返回前 K 条结果", "default": 5},
                },
                "required": ["confirmed_symptoms", "query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "select_next_question",
            "description": "基于信息熵与特征重要性，从当前候选疾病中选择最能缩小范围的下一轮追问症状及口语化解释。",
            "parameters": {
                "type": "object",
                "properties": {
                    "confirmed_symptoms": {"type": "array", "items": {"type": "string"}},
                    "denied_symptoms": {"type": "array", "items": {"type": "string"}},
                    "asked_symptoms": {"type": "array", "items": {"type": "string"}},
                    "query": {"type": "string", "default": ""},
                },
                "required": ["confirmed_symptoms"],
            },
        },
    },
]


@dataclass(frozen=True)
class ToolCallRecord:
    tool_name: str
    arguments: Dict[str, Any]
    ok: bool
    latency_ms: float
    result_summary: Dict[str, Any]
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "arguments": self.arguments,
            "ok": self.ok,
            "latency_ms": round(self.latency_ms, 2),
            "result_summary": self.result_summary,
            "error": self.error,
        }


class ToolRegistry:
    """Executes registered Harness tools with timing, schema safety, and error capture."""

    def __init__(self, kb: MedicalKnowledgeBase) -> None:
        self.kb = kb
        self._handlers: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {
            "check_red_flags": self._tool_check_red_flags,
            "extract_and_normalize_symptoms": self._tool_extract_symptoms,
            "search_medical_kb": self._tool_search_kb,
            "select_next_question": self._tool_select_next_question,
        }

    def execute(self, tool_name: str, arguments: Dict[str, Any]) -> tuple[Dict[str, Any], ToolCallRecord]:
        t0 = time.perf_counter()
        handler = self._handlers.get(tool_name)
        if handler is None:
            latency = (time.perf_counter() - t0) * 1000.0
            err = f"Unknown tool: {tool_name}"
            record = ToolCallRecord(
                tool_name=tool_name,
                arguments=arguments,
                ok=False,
                latency_ms=latency,
                result_summary={},
                error=err,
            )
            return {"error": err}, record

        try:
            payload = handler(arguments)
            latency = (time.perf_counter() - t0) * 1000.0
            summary = self._summarize(tool_name, payload)
            record = ToolCallRecord(
                tool_name=tool_name,
                arguments=arguments,
                ok=True,
                latency_ms=latency,
                result_summary=summary,
            )
            return payload, record
        except Exception as exc:
            latency = (time.perf_counter() - t0) * 1000.0
            record = ToolCallRecord(
                tool_name=tool_name,
                arguments=arguments,
                ok=False,
                latency_ms=latency,
                result_summary={},
                error=f"{type(exc).__name__}: {exc}",
            )
            return {"error": str(exc)}, record

    @staticmethod
    def _summarize(tool_name: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        if tool_name == "check_red_flags":
            return {
                "triggered": payload.get("triggered", False),
                "severity": payload.get("severity", "NONE"),
                "rule_ids": [r["rule_id"] for r in payload.get("matched_rules", [])],
            }
        if tool_name == "extract_and_normalize_symptoms":
            return {
                "confirmed": payload.get("confirmed", []),
                "denied": payload.get("denied", []),
                "match_count": len(payload.get("matches", [])),
            }
        if tool_name == "search_medical_kb":
            results = payload.get("results", [])
            return {
                "hit_count": len(results),
                "top_diseases": [f"{r['doc_id']}:{r['disease_name']}" for r in results[:3]],
                "rag_debug": payload.get("debug", {}),
            }
        if tool_name == "select_next_question":
            q = payload.get("next_question")
            if not q:
                return {"selected": None}
            return {
                "selected": q["symptom"],
                "candidate_coverage": q.get("candidate_coverage"),
                "info_gain_score": q.get("info_gain_score"),
            }
        return {}

    def _tool_check_red_flags(self, args: Dict[str, Any]) -> Dict[str, Any]:
        res = check_red_flags(
            text=str(args.get("text", "")),
            symptoms=list(args.get("symptoms") or []),
        )
        return res.to_dict()

    def _tool_extract_symptoms(self, args: Dict[str, Any]) -> Dict[str, Any]:
        res = self.kb.lexicon.extract_symptoms(str(args.get("text", "")))
        return res.to_dict()

    def _tool_search_kb(self, args: Dict[str, Any]) -> Dict[str, Any]:
        confirmed = list(args.get("confirmed_symptoms") or [])
        denied = list(args.get("denied_symptoms") or [])
        query = str(args.get("query", ""))
        top_k = max(1, min(int(args.get("top_k", 5)), 15))
        results, debug = self.kb.search(
            confirmed_symptoms=confirmed,
            denied_symptoms=denied,
            query=query,
            top_k=top_k,
        )
        return {"results": [r.to_dict() for r in results], "debug": debug}

    def _tool_select_next_question(self, args: Dict[str, Any]) -> Dict[str, Any]:
        confirmed = list(args.get("confirmed_symptoms") or [])
        denied = list(args.get("denied_symptoms") or [])
        asked = list(args.get("asked_symptoms") or [])
        query = str(args.get("query", ""))
        candidates, _ = self.kb.search(
            confirmed_symptoms=confirmed,
            denied_symptoms=denied,
            query=query,
            top_k=10,
        )
        next_q = self.kb.select_discriminative_symptom(
            candidates=candidates,
            confirmed_symptoms=confirmed,
            denied_symptoms=denied,
            asked_symptoms=asked,
        )
        return {"next_question": next_q}
