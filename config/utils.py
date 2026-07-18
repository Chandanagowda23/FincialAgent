"""Shared utilities: hashing, audit log, cost tracking, LLM clients."""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, TypeVar

import structlog
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import BaseModel

from config.logging import init_logging
from config.settings import Settings, get_settings
from schemas.state import CostRecord

settings = get_settings()
init_logging(settings)

logger = structlog.get_logger()

T = TypeVar("T", bound=BaseModel)


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def append_audit(event: dict[str, Any], path: str | None = None) -> None:
    settings = get_settings()
    log_path = Path(path or settings.audit_log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {"ts": datetime.utcnow().isoformat(), **event}
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")


def estimate_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    settings: Settings | None = None,
) -> CostRecord:
    """Estimate USD cost and strong-model baseline for the same token counts."""
    s = settings or get_settings()
    is_fast = "mini" in model or "haiku" in model.lower()

    if is_fast:
        cost = (
            input_tokens * s.fast_input_cost_per_m
            + output_tokens * s.fast_output_cost_per_m
        ) / 1_000_000
    else:
        cost = (
            input_tokens * s.strong_input_cost_per_m
            + output_tokens * s.strong_output_cost_per_m
        ) / 1_000_000

    baseline = (
        input_tokens * s.strong_input_cost_per_m
        + output_tokens * s.strong_output_cost_per_m
    ) / 1_000_000

    return CostRecord(
        step="",
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost_usd=round(cost, 6),
        baseline_cost_usd=round(baseline, 6),
    )


def get_llm(
    tier: Literal["fast", "strong"] = "fast",
    settings: Settings | None = None,
) -> ChatOpenAI:
    s = settings or get_settings()
    _maybe_enable_langsmith(s)
    model = s.fast_model if tier == "fast" else s.strong_model
    return ChatOpenAI(
        model=model,
        api_key=s.openai_api_key or None,
        temperature=0,
    )


def get_embeddings(settings: Settings | None = None) -> OpenAIEmbeddings:
    s = settings or get_settings()
    return OpenAIEmbeddings(
        model=s.embedding_model,
        api_key=s.openai_api_key or None,
    )


_langsmith_configured = False


def _maybe_enable_langsmith(settings: Settings) -> None:
    """Enable LangSmith tracing when configured (no-op otherwise)."""
    global _langsmith_configured
    if _langsmith_configured or not settings.langsmith_tracing:
        return
    import os

    if settings.langsmith_api_key:
        os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
    _langsmith_configured = True
    logger.info("langsmith_enabled", project=settings.langsmith_project)


class TimedStep:
    """Context manager that records latency for agent traces."""

    def __init__(self, name: str):
        self.name = name
        self.start = 0.0
        self.elapsed_ms = 0.0

    def __enter__(self) -> TimedStep:
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args: Any) -> None:
        self.elapsed_ms = (time.perf_counter() - self.start) * 1000


def structured_invoke(
    llm: ChatOpenAI,
    schema: type[T],
    prompt: str,
    *,
    max_retries: int = 2,
) -> T:
    """Invoke LLM with Pydantic schema enforcement + automatic retry."""
    structured = llm.with_structured_output(schema)
    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            result = structured.invoke(prompt)
            if isinstance(result, schema):
                return result
            return schema.model_validate(result)
        except Exception as e:  # noqa: BLE001
            last_err = e
            logger.warning("structured_output_retry", attempt=attempt, error=str(e))
    raise RuntimeError(f"Structured output failed after retries: {last_err}")
