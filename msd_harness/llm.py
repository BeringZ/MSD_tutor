"""Unified OpenAI-compatible LLM client with retry, timeout, and deterministic fallback."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import httpx

from msd_harness.config import HarnessConfig


@dataclass(frozen=True)
class LLMToolCall:
    name: str
    arguments: Dict[str, Any]


@dataclass(frozen=True)
class LLMResponse:
    ok: bool
    content: str = ""
    tool_calls: List[LLMToolCall] = field(default_factory=list)
    latency_ms: float = 0.0
    model: str = ""
    error: Optional[str] = None


class LLMClient:
    """Calls any OpenAI-compatible /chat/completions endpoint (OpenAI, DeepSeek, Qwen, vLLM)."""

    def __init__(self, config: HarnessConfig, transport: Optional[httpx.BaseTransport] = None) -> None:
        self.config = config
        self._transport = transport

    @property
    def enabled(self) -> bool:
        return self.config.effective_mode == "llm_tool_calling" and bool(self.config.llm_api_key)

    def chat(
        self,
        messages: List[Dict[str, Any]],
        *,
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.1,
    ) -> LLMResponse:
        if not self.enabled:
            return LLMResponse(ok=False, error="LLM disabled (offline mode or missing API key)")

        url = f"{self.config.llm_base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.config.llm_api_key}",
            "Content-Type": "application/json",
        }
        payload: Dict[str, Any] = {
            "model": self.config.llm_model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        last_error: Optional[str] = None
        max_attempts = max(1, self.config.llm_max_retries + 1)
        t0 = time.perf_counter()

        for attempt in range(max_attempts):
            try:
                with httpx.Client(
                    timeout=self.config.llm_timeout_seconds,
                    transport=self._transport,
                ) as client:
                    resp = client.post(url, headers=headers, json=payload)

                if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_attempts - 1:
                    last_error = f"HTTP {resp.status_code}"
                    time.sleep(0.25 * (attempt + 1))
                    continue

                resp.raise_for_status()
                data = resp.json()
                message = data["choices"][0]["message"]
                content = message.get("content") or ""
                parsed_calls: List[LLMToolCall] = []

                for tc in message.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    name = str(fn.get("name") or "").strip()
                    raw_args = fn.get("arguments") or "{}"
                    try:
                        args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    except (json.JSONDecodeError, TypeError):
                        args = {}
                    if name:
                        parsed_calls.append(LLMToolCall(name=name, arguments=args))

                return LLMResponse(
                    ok=True,
                    content=content,
                    tool_calls=parsed_calls,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    model=self.config.llm_model,
                )
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                if attempt < max_attempts - 1:
                    time.sleep(0.25 * (attempt + 1))
                    continue
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                break

        return LLMResponse(
            ok=False,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            model=self.config.llm_model,
            error=last_error or "Unknown LLM error",
        )
