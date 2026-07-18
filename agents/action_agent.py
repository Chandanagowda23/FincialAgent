"""Action Agent — confidence-gated alerts (Slack) or human-review queue."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import structlog

from config.settings import get_settings
from config.utils import TimedStep, append_audit
from schemas.state import ActionDecision, AgentTrace, GraphState

logger = structlog.get_logger()


def _queue_human_review(state: GraphState, reason: str) -> None:
    settings = get_settings()
    path = Path(settings.review_queue_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "run_id": state.run_id,
        "ticker": state.event.ticker,
        "reason": reason,
        "memo_title": state.memo.title if state.memo else None,
        "findings": [f.model_dump() for f in state.findings],
        "max_confidence": max((f.confidence for f in state.findings), default=0.0),
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")


def _send_slack(webhook: str, text: str) -> bool:
    try:
        resp = httpx.post(webhook, json={"text": text}, timeout=15.0)
        resp.raise_for_status()
        return True
    except httpx.HTTPError as e:
        logger.error("slack_failed", error=str(e))
        return False


def action_node(state: GraphState) -> dict:
    settings = get_settings()
    with TimedStep("action") as timer:
        approved = [v for v in state.verifications if v.approved]
        max_conf = max((v.confidence_adjusted for v in approved), default=0.0)
        if not approved and state.findings:
            max_conf = max((f.confidence for f in state.findings), default=0.0)

        if max_conf >= settings.alert_confidence_threshold and approved:
            channels = []
            dispatched = False
            text = (
                f"*FinOps Sentinel Alert — {state.event.ticker}*\n"
                f"Confidence: {max_conf:.2f}\n"
                f"{state.memo.title if state.memo else 'Material anomaly detected'}\n"
            )
            if state.memo:
                text += f"\n{state.memo.markdown[:1500]}"
            if settings.slack_webhook_url:
                dispatched = _send_slack(settings.slack_webhook_url, text)
                channels.append("slack")
            else:
                # Log-only mode when webhook unset
                append_audit({"agent": "action", "mode": "log_alert", "text": text[:500]})
                channels.append("audit_log")
                dispatched = True

            decision = ActionDecision(
                action="alert",
                reason=f"confidence {max_conf:.2f} >= {settings.alert_confidence_threshold}",
                channels=channels,
                dispatched=dispatched,
            )
        elif max_conf >= settings.human_review_threshold:
            _queue_human_review(state, f"confidence {max_conf:.2f} below alert threshold")
            decision = ActionDecision(
                action="human_review",
                reason=f"{settings.human_review_threshold} <= conf {max_conf:.2f} < {settings.alert_confidence_threshold}",
                channels=["human_review_queue"],
                dispatched=True,
            )
        else:
            decision = ActionDecision(
                action="discard",
                reason=f"confidence {max_conf:.2f} below review threshold",
                channels=[],
                dispatched=False,
            )

        append_audit(
            {
                "agent": "action",
                "run_id": state.run_id,
                "ticker": state.event.ticker,
                "decision": decision.model_dump(),
                "cost_usd": state.total_cost_usd,
                "baseline_cost_usd": state.baseline_cost_usd,
                "savings_pct": state.cost_savings_pct,
            }
        )

        return {
            "action": decision,
            "traces": [
                AgentTrace(
                    step="action",
                    status="ok",
                    detail=f"{decision.action}: {decision.reason}",
                    latency_ms=timer.elapsed_ms,
                )
            ],
        }
