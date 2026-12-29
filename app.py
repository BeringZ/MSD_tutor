"""FastAPI service for MSD Tutor — Medical Pre-Consultation LLM Harness Engineering Demo."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from msd_harness.agent import TriageHarnessAgent
from msd_harness.config import HarnessConfig, PROJECT_ROOT

_agent_instance: Optional[TriageHarnessAgent] = None


def get_agent() -> TriageHarnessAgent:
    global _agent_instance
    if _agent_instance is None:
        cfg = HarnessConfig.from_env()
        _agent_instance = TriageHarnessAgent(config=cfg)
    return _agent_instance


def set_agent(agent: TriageHarnessAgent) -> None:
    """Allow dependency injection in automated tests."""
    global _agent_instance
    _agent_instance = agent


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_agent()
    yield


app = FastAPI(
    title="MSD Tutor Harness API",
    version="2.0.0",
    description="医疗预诊 LLM Harness 工程演示服务（PII 脱敏 + 急症红旗拦截 + 混合 RAG 重排 + 工具调用 + Trace 审计）",
    lifespan=lifespan,
)

templates = Jinja2Templates(directory=str(PROJECT_ROOT / "templates"))
SESSION_COOKIE_NAME = "msd_session_id"


# --- Pydantic Request Schemas ---

class TriageStartRequest(BaseModel):
    text: Optional[str] = Field(default=None, description="自然语言主诉描述")
    symptoms: Optional[List[str]] = Field(default=None, description="兼容旧版症状列表")
    session_id: Optional[str] = Field(default=None, description="可选自定义会话 ID")


class TriageAnswerRequest(BaseModel):
    session_id: Optional[str] = Field(default=None)
    symptom: str = Field(..., min_length=1)
    answer: str = Field(..., min_length=1)


class KBSearchRequest(BaseModel):
    query: str = Field(default="")
    confirmed_symptoms: List[str] = Field(default_factory=list)
    denied_symptoms: List[str] = Field(default_factory=list)
    top_k: int = Field(default=5, ge=1, le=20)


# --- UI & Health ---

@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    agent = get_agent()
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "kb_version": agent.kb.kb_version,
            "disease_count": len(agent.kb.documents),
            "symptom_count": len(agent.kb.symptom_vocab),
            "execution_mode": agent.config.effective_mode,
        },
    )


@app.get("/health")
def health() -> Dict[str, Any]:
    agent = get_agent()
    return {
        "status": "ok",
        "version": "2.0.0",
        "kb_version": agent.kb.kb_version,
        "disease_count": len(agent.kb.documents),
        "symptom_count": len(agent.kb.symptom_vocab),
        "execution_mode": agent.config.effective_mode,
        "llm_model": agent.config.llm_model if agent.llm.enabled else None,
        "active_sessions": len(agent.sessions),
    }


# --- Modern v1 Harness API ---

@app.post("/api/v1/triage/start")
def api_triage_start(body: TriageStartRequest, response: Response) -> Dict[str, Any]:
    raw_text = (body.text or "").strip()
    if not raw_text and body.symptoms:
        raw_text = "，".join(s.strip() for s in body.symptoms if s and s.strip())
    result = get_agent().start_session(raw_text, session_id=body.session_id)
    response.set_cookie(key=SESSION_COOKIE_NAME, value=result["session_id"], httponly=True, samesite="lax")
    return result


@app.post("/api/v1/triage/answer")
def api_triage_answer(body: TriageAnswerRequest, request: Request) -> JSONResponse:
    sid = body.session_id or request.cookies.get(SESSION_COOKIE_NAME)
    if not sid:
        return JSONResponse({"status": "error", "message": "缺少 session_id"}, status_code=400)
    result = get_agent().answer_followup(sid, body.symptom, body.answer)
    if result.get("status") == "error":
        code = 404 if "不存在" in result.get("message", "") else 400
        return JSONResponse(result, status_code=code)
    return JSONResponse(result)


@app.get("/api/v1/triage/{session_id}")
def api_triage_status(session_id: str) -> Dict[str, Any]:
    status = get_agent().get_session(session_id)
    if status is None:
        raise HTTPException(status_code=404, detail="诊断会话已过期或不存在")
    return status


@app.delete("/api/v1/triage/{session_id}")
def api_triage_delete(session_id: str) -> Dict[str, Any]:
    deleted = get_agent().clear_session(session_id)
    return {"status": "success", "deleted": deleted, "session_id": session_id}


@app.get("/api/v1/traces/{session_id}")
def api_traces(session_id: str) -> Dict[str, Any]:
    traces = get_agent().get_traces(session_id)
    if traces is None:
        raise HTTPException(status_code=404, detail="未找到该会话的 Trace 记录")
    return {"session_id": session_id, "trace_count": len(traces), "traces": traces}


@app.post("/api/v1/kb/search")
def api_kb_search(body: KBSearchRequest) -> Dict[str, Any]:
    agent = get_agent()
    results, debug = agent.kb.search(
        confirmed_symptoms=body.confirmed_symptoms,
        denied_symptoms=body.denied_symptoms,
        query=body.query,
        top_k=body.top_k,
    )
    return {
        "kb_version": agent.kb.kb_version,
        "count": len(results),
        "results": [r.to_dict() for r in results],
        "debug": debug,
    }


@app.get("/api/v1/eval/latest")
def api_eval_latest() -> Dict[str, Any]:
    eval_file = PROJECT_ROOT / "runs" / "eval_latest.json"
    if not eval_file.exists():
        baseline_file = PROJECT_ROOT / "eval" / "baseline.json"
        if baseline_file.exists():
            return json.loads(baseline_file.read_text(encoding="utf-8"))
        raise HTTPException(status_code=404, detail="尚未生成评测报告，请先运行 scripts/run_eval.py")
    return json.loads(eval_file.read_text(encoding="utf-8"))


# --- Backwards-Compatible Legacy Flask Routes ---

@app.post("/start_diagnosis")
def legacy_start_diagnosis(body: TriageStartRequest, response: Response) -> Dict[str, Any]:
    return api_triage_start(body, response)


@app.post("/answer_question")
def legacy_answer_question(body: TriageAnswerRequest, request: Request) -> JSONResponse:
    return api_triage_answer(body, request)


@app.get("/get_result")
def legacy_get_result(request: Request, session_id: Optional[str] = None) -> JSONResponse:
    sid = session_id or request.cookies.get(SESSION_COOKIE_NAME)
    if not sid:
        return JSONResponse({"status": "error", "message": "未找到诊断会话"}, status_code=400)
    status = get_agent().get_session(sid)
    if status is None:
        return JSONResponse({"status": "error", "message": "诊断会话已过期或不存在"}, status_code=404)
    if not status["diagnosis_complete"]:
        return JSONResponse({"status": "error", "message": "诊断尚未完成"}, status_code=400)
    return JSONResponse(status["last_response"])


@app.get("/session_status")
def legacy_session_status(request: Request, session_id: Optional[str] = None) -> JSONResponse:
    sid = session_id or request.cookies.get(SESSION_COOKIE_NAME)
    if not sid:
        return JSONResponse({"status": "error", "message": "未找到诊断会话"}, status_code=400)
    status = get_agent().get_session(sid)
    if status is None:
        return JSONResponse({"status": "error", "message": "诊断会话已过期或不存在"}, status_code=404)
    return JSONResponse(status)


@app.post("/clear_session")
def legacy_clear_session(request: Request, response: Response, session_id: Optional[str] = None) -> Dict[str, Any]:
    sid = session_id or request.cookies.get(SESSION_COOKIE_NAME)
    if sid:
        get_agent().clear_session(sid)
    response.delete_cookie(SESSION_COOKIE_NAME)
    return {"status": "success", "message": "会话已清除"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
