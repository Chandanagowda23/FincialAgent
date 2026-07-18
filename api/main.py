"""FastAPI backend — watchlist runs, memos, traces, human-review queue, metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from config.settings import get_settings
from observability.metrics import metrics_response
from orchestration.graph import run_pipeline
from schemas.state import EventType
from store.memos import get_run, list_runs, resolve_review

app = FastAPI(
    title="FinOps Sentinel",
    description="Autonomous financial research & alerting copilot",
    version="0.1.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class RunRequest(BaseModel):
    ticker: str
    event_type: EventType = EventType.SCHEDULED_DIGEST
    query: str | None = None
    filing_limit: int = 3


class RunResponse(BaseModel):
    run_id: str
    ticker: str
    memo_title: str | None = None
    memo_markdown: str | None = None
    action: str | None = None
    findings_count: int = 0
    total_cost_usd: float = 0.0
    baseline_cost_usd: float = 0.0
    cost_savings_pct: float | None = None
    traces: list[dict[str, Any]] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class ReviewDecision(BaseModel):
    run_id: str
    decision: Literal["approve_alert", "dismiss", "escalate"]
    notes: str = ""


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": "0.1.0"}


@app.get("/metrics")
def metrics() -> Response:
    body, content_type = metrics_response()
    return Response(content=body, media_type=content_type)


@app.get("/watchlist")
def watchlist() -> dict[str, list[str]]:
    return {"tickers": get_settings().tickers}


@app.post("/run", response_model=RunResponse)
def run(req: RunRequest) -> RunResponse:
    settings = get_settings()
    if not settings.openai_api_key:
        raise HTTPException(400, "OPENAI_API_KEY not configured")

    payload: dict[str, Any] = {"filing_limit": req.filing_limit}
    if req.query:
        payload["query"] = req.query

    try:
        state = run_pipeline(req.ticker, req.event_type, payload)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, str(e)) from e

    return RunResponse(
        run_id=state.run_id,
        ticker=state.event.ticker,
        memo_title=state.memo.title if state.memo else None,
        memo_markdown=state.memo.markdown if state.memo else None,
        action=state.action.action if state.action else None,
        findings_count=len(state.findings),
        total_cost_usd=state.total_cost_usd,
        baseline_cost_usd=state.baseline_cost_usd,
        cost_savings_pct=state.cost_savings_pct,
        traces=[t.model_dump() if hasattr(t, "model_dump") else t for t in state.traces],
        errors=state.errors,
    )


@app.get("/runs")
def runs(limit: int = 50) -> dict[str, list]:
    return {"runs": list_runs(limit=limit)}


@app.get("/runs/{run_id}")
def run_detail(run_id: str) -> dict[str, Any]:
    record = get_run(run_id)
    if not record:
        raise HTTPException(404, "run not found")
    return record


@app.get("/audit/recent")
def recent_audit(limit: int = 50) -> dict[str, list]:
    path = Path(get_settings().audit_log_path)
    if not path.exists():
        return {"events": []}
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    events = [json.loads(line) for line in lines[-limit:]]
    return {"events": list(reversed(events))}


@app.get("/review/queue")
def review_queue(limit: int = 50) -> dict[str, list]:
    settings = get_settings()
    path = Path(settings.review_queue_path)
    if not path.exists():
        return {"items": []}
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    items = [json.loads(line) for line in lines[-limit:]]
    return {"items": list(reversed(items))}


@app.post("/review/resolve")
def review_resolve(body: ReviewDecision) -> dict[str, Any]:
    return resolve_review(body.run_id, body.decision, body.notes)
