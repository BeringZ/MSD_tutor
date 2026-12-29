"""Configuration loading for MSD Tutor Harness."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_api_key() -> str | None:
    for env_name in ("LLM_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY", "DASHSCOPE_API_KEY"):
        value = os.getenv(env_name, "").strip()
        if value:
            return value
    return None


@dataclass(frozen=True)
class HarnessConfig:
    """Runtime configuration loaded from environment variables / .env."""

    llm_mode: str = "auto"  # auto | llm | offline
    llm_api_key: str | None = None
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"
    llm_timeout_seconds: float = 20.0
    llm_max_retries: int = 2

    embedding_api_key: str | None = None
    embedding_base_url: str | None = None
    embedding_model: str | None = None

    max_followup_rounds: int = 5
    top_k: int = 5
    audit_log_path: Path = field(default_factory=lambda: PROJECT_ROOT / "runs" / "audit_traces.jsonl")
    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data")
    processed_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "processed_results")

    @property
    def effective_mode(self) -> str:
        """Resolve effective execution mode based on config and API key availability."""
        mode = self.llm_mode.lower().strip()
        if mode == "offline":
            return "offline_deterministic"
        if mode == "llm":
            return "llm_tool_calling" if self.llm_api_key else "offline_deterministic"
        # auto
        return "llm_tool_calling" if self.llm_api_key else "offline_deterministic"

    @classmethod
    def from_env(
        cls,
        *,
        llm_mode: str | None = None,
        audit_log_path: Path | str | None = None,
        max_followup_rounds: int | None = None,
        env_file: Path | str | None = None,
    ) -> "HarnessConfig":
        """Load configuration from .env and process environment."""
        load_dotenv(env_file or PROJECT_ROOT / ".env", override=False)

        resolved_mode = (llm_mode or os.getenv("LLM_MODE", "auto")).lower().strip()
        if resolved_mode not in {"auto", "llm", "offline"}:
            resolved_mode = "auto"

        raw_audit = audit_log_path or os.getenv("AUDIT_LOG_PATH", "runs/audit_traces.jsonl")
        audit_path = Path(raw_audit)
        if not audit_path.is_absolute():
            audit_path = PROJECT_ROOT / audit_path

        raw_data = Path(os.getenv("DATA_DIR", "data"))
        data_dir = raw_data if raw_data.is_absolute() else PROJECT_ROOT / raw_data

        raw_processed = Path(os.getenv("PROCESSED_DIR", "processed_results"))
        processed_dir = raw_processed if raw_processed.is_absolute() else PROJECT_ROOT / raw_processed

        rounds = max_followup_rounds
        if rounds is None:
            rounds = int(os.getenv("MAX_FOLLOWUP_ROUNDS", "5"))

        return cls(
            llm_mode=resolved_mode,
            llm_api_key=_resolve_api_key(),
            llm_base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
            llm_model=os.getenv("LLM_MODEL", "gpt-4o-mini").strip(),
            llm_timeout_seconds=float(os.getenv("LLM_TIMEOUT_SECONDS", "20.0")),
            llm_max_retries=int(os.getenv("LLM_MAX_RETRIES", "2")),
            embedding_api_key=os.getenv("EMBEDDING_API_KEY", "").strip() or None,
            embedding_base_url=os.getenv("EMBEDDING_BASE_URL", "").strip().rstrip("/") or None,
            embedding_model=os.getenv("EMBEDDING_MODEL", "").strip() or None,
            max_followup_rounds=max(1, rounds),
            audit_log_path=audit_path,
            data_dir=data_dir,
            processed_dir=processed_dir,
        )
