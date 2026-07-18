"""Persist run memos for the dashboard and audit trail."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from config.settings import get_settings
from schemas.state import GraphState

settings = get_settings()
MEMO_DIR = Path(settings.memo_dir)


def save_run(state: GraphState) -> Path:
    MEMO_DIR.mkdir(parents=True, exist_ok=True)
    path = MEMO_DIR / f"{state.run_id}.json"
    record: dict[str, Any] = {
        "run_id": state.run_id,
        "ticker": state.event.ticker,
        "event_type": state.event.event_type.value,
        "saved_at": datetime.now(UTC).isoformat(),
        "memo_title": state.memo.title if state.memo else None,
        "memo_markdown": state.memo.markdown if state.memo else None,
        "action": state.action.action if state.action else None,
        "action_reason": state.action.reason if state.action else None,
        "findings": [f.model_dump() for f in state.findings],
        "verifications": [v.model_dump() for v in state.verifications],
        "quant_signals": [q.model_dump() for q in state.quant_signals],
        "citations": [c.model_dump() for c in state.citations],
        "traces": [t.model_dump() if hasattr(t, "model_dump") else t for t in state.traces],
        "total_cost_usd": state.total_cost_usd,
        "baseline_cost_usd": state.baseline_cost_usd,
        "cost_savings_pct": state.cost_savings_pct,
        "errors": state.errors,
    }
    path.write_text(json.dumps(record, default=str, indent=2), encoding="utf-8")

    # Append to index for listing
    index = MEMO_DIR / "index.jsonl"
    with index.open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "run_id": state.run_id,
                    "ticker": state.event.ticker,
                    "memo_title": record["memo_title"],
                    "action": record["action"],
                    "saved_at": record["saved_at"],
                    "cost_usd": state.total_cost_usd,
                    "findings_count": len(state.findings),
                }
            )
            + "\n"
        )
    return path


def list_runs(limit: int = 50) -> list[dict[str, Any]]:
    index = MEMO_DIR / "index.jsonl"
    if not index.exists():
        return []
    lines = index.read_text(encoding="utf-8").strip().splitlines()
    items = [json.loads(line) for line in lines[-limit:]]
    return list(reversed(items))


def get_run(run_id: str) -> dict[str, Any] | None:
    path = MEMO_DIR / f"{run_id}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_review(run_id: str, decision: str, notes: str = "") -> dict[str, Any]:
    """Record human review outcome (approve_alert | dismiss | escalate)."""
    settings = get_settings()
    path = Path(settings.review_log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "run_id": run_id,
        "decision": decision,
        "notes": notes,
        "ts": datetime.now(UTC).isoformat(),
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return record
