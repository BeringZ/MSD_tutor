"""Tests for TriageHarnessAgent, LLM tool-calling + fallback, and FastAPI endpoints."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

import app as app_module
from msd_harness.agent import TriageHarnessAgent
from msd_harness.config import HarnessConfig, PROJECT_ROOT
from msd_harness.llm import LLMClient


def _build_test_agent(tmp_path: Path, **kwargs) -> TriageHarnessAgent:
    audit_path = tmp_path / "audit_traces.jsonl"
    cfg = HarnessConfig(
        llm_mode=kwargs.pop("llm_mode", "offline"),
        llm_api_key=kwargs.pop("llm_api_key", None),
        llm_base_url="https://mock.llm.local/v1",
        llm_model="mock-medical",
        llm_max_retries=0,
        audit_log_path=audit_path,
        data_dir=PROJECT_ROOT / "data",
        processed_dir=PROJECT_ROOT / "processed_results",
    )
    return TriageHarnessAgent(config=cfg, **kwargs)


def test_api_health_and_kb_search(tmp_path: Path) -> None:
    agent = _build_test_agent(tmp_path)
    app_module.set_agent(agent)
    client = TestClient(app_module.app)

    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["disease_count"] == 412
    assert data["execution_mode"] == "offline_deterministic"

    search_resp = client.post(
        "/api/v1/kb/search",
        json={"confirmed_symptoms": ["多尿", "口渴", "体重减轻"], "top_k": 3},
    )
    assert search_resp.status_code == 200
    sdata = search_resp.json()
    assert sdata["count"] == 3
    assert sdata["results"][0]["disease_name"] == "糖尿病"


def test_api_multiturn_and_trace_and_legacy_compat(tmp_path: Path) -> None:
    agent = _build_test_agent(tmp_path)
    app_module.set_agent(agent)
    client = TestClient(app_module.app)

    # Start triage
    start = client.post("/api/v1/triage/start", json={"text": "最近疲劳、乏力，脸色发白"})
    assert start.status_code == 200
    payload = start.json()
    sid = payload["session_id"]
    assert payload["status"] in {"question", "result"}
    assert payload["trace"]["tool_calls"]

    # Step through follow-ups if needed
    cur = payload
    steps = 0
    while cur["status"] == "question" and steps < 6:
        ans = client.post(
            "/api/v1/triage/answer",
            json={"session_id": sid, "symptom": cur["symptom"], "answer": "no"},
        )
        assert ans.status_code == 200
        cur = ans.json()
        steps += 1
    assert cur["status"] == "result"
    assert cur["citations"]

    # Fetch traces
    tr = client.get(f"/api/v1/traces/{sid}")
    assert tr.status_code == 200
    assert tr.json()["trace_count"] >= 1

    # Legacy Flask-compatible endpoints
    leg = client.post("/start_diagnosis", json={"symptoms": ["发烧", "腹泻", "腹痛", "恶心"]})
    assert leg.status_code == 200
    assert "session_id" in leg.json()


def test_api_red_flag_and_pii_zero_leakage(tmp_path: Path) -> None:
    audit_path = tmp_path / "audit_traces.jsonl"
    agent = _build_test_agent(tmp_path)
    app_module.set_agent(agent)
    client = TestClient(app_module.app)

    raw = "我叫张伟，电话13800138000，突发剧烈胸痛伴呼吸困难出冷汗"
    resp = client.post("/api/v1/triage/start", json={"text": raw})
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "emergency"
    assert data["urgency"] == "EMERGENCY"
    assert data["recommended_department"] == "急诊科"
    assert "张伟" not in json.dumps(data, ensure_ascii=False)
    assert "13800138000" not in json.dumps(data, ensure_ascii=False)

    audit_text = audit_path.read_text(encoding="utf-8")
    assert "张伟" not in audit_text
    assert "13800138000" not in audit_text


def test_api_gibberish_returns_clarify(tmp_path: Path) -> None:
    agent = _build_test_agent(tmp_path)
    app_module.set_agent(agent)
    client = TestClient(app_module.app)

    resp = client.post("/api/v1/triage/start", json={"text": "今天天气真不错哈哈哈"})
    assert resp.status_code == 200
    assert resp.json()["status"] == "clarify"


def test_mocked_llm_tool_calling_and_timeout_fallback(tmp_path: Path) -> None:
    # 1. Mock successful tool-calling response
    def ok_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body.get("tools"):
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "extract_and_normalize_symptoms",
                                            "arguments": json.dumps({"text": "多尿 口渴 体重减轻"}),
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "建议就诊内分泌科 [disease:163]。"}}]
            },
        )

    cfg_ok = HarnessConfig(
        llm_mode="llm",
        llm_api_key="sk-test",
        llm_base_url="https://mock.llm.local/v1",
        llm_model="mock-med",
        llm_max_retries=0,
        audit_log_path=tmp_path / "llm_ok.jsonl",
        data_dir=PROJECT_ROOT / "data",
        processed_dir=PROJECT_ROOT / "processed_results",
    )
    agent_ok = TriageHarnessAgent(
        config=cfg_ok,
        llm_client=LLMClient(cfg_ok, transport=httpx.MockTransport(ok_handler)),
    )
    res_ok = agent_ok.start_session("我最近多尿、口渴、体重下降")
    assert res_ok["execution_mode"] == "llm_tool_calling"
    assert "多尿" in res_ok["confirmed_symptoms"]

    # 2. Mock timeout -> clean fallback without raising
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("upstream timeout")

    cfg_err = HarnessConfig(
        llm_mode="llm",
        llm_api_key="sk-test",
        llm_base_url="https://mock.llm.local/v1",
        llm_model="mock-med",
        llm_max_retries=0,
        audit_log_path=tmp_path / "llm_err.jsonl",
        data_dir=PROJECT_ROOT / "data",
        processed_dir=PROJECT_ROOT / "processed_results",
    )
    agent_err = TriageHarnessAgent(
        config=cfg_err,
        llm_client=LLMClient(cfg_err, transport=httpx.MockTransport(timeout_handler)),
    )
    res_err = agent_err.start_session("最近多尿、口渴、体重下降")
    assert res_err["status"] in {"question", "result"}
    assert res_err["execution_mode"] == "llm_fallback_on_error"
    assert "ReadTimeout" in (res_err["trace"]["fallback_reason"] or "")
