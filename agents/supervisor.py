"""Supervisor — routes watchlist events to specialist agents."""

from __future__ import annotations

from pydantic import BaseModel, Field

from config.utils import get_llm, structured_invoke
from schemas.state import EventType, GraphState


class RouteDecision(BaseModel):
    next_agents: list[str] = Field(
        description="Ordered specialist agents to run",
    )
    rationale: str


VALID_AGENTS = {
    "ingest",
    "research",
    "quant",
    "anomaly",
    "verifier",
    "report",
    "action",
    "end",
}


# Deterministic fallback routes — no LLM needed for known event types
DEFAULT_ROUTES: dict[EventType, list[str]] = {
    EventType.NEW_FILING: ["ingest", "research", "quant", "anomaly", "verifier", "report", "action"],
    EventType.PRICE_MOVE: ["ingest", "quant", "research", "anomaly", "verifier", "report", "action"],
    EventType.SCHEDULED_DIGEST: [
        "ingest",
        "quant",
        "research",
        "anomaly",
        "verifier",
        "report",
        "action",
    ],
    EventType.MANUAL: ["research", "quant", "anomaly", "verifier", "report", "action"],
}


def route_event(state: GraphState, use_llm: bool = False) -> list[str]:
    """Return ordered agent pipeline. LLM routing optional for novel events."""
    event_type = state.event.event_type
    if not use_llm or event_type in DEFAULT_ROUTES:
        return DEFAULT_ROUTES.get(event_type, DEFAULT_ROUTES[EventType.MANUAL])

    llm = get_llm("fast")
    prompt = f"""You are the FinOps Sentinel supervisor.
Event type: {event_type.value}
Ticker: {state.event.ticker}
Payload: {state.event.payload}

Choose an ordered subset of agents from: {sorted(VALID_AGENTS - {"end"})}.
Always end with verifier before report/action when findings are possible.
"""
    decision = structured_invoke(llm, RouteDecision, prompt)
    agents = [a for a in decision.next_agents if a in VALID_AGENTS and a != "end"]
    return agents or DEFAULT_ROUTES[EventType.MANUAL]


def supervisor_node(state: GraphState) -> dict:
    pipeline = route_event(state)
    # Store remaining pipeline in next_agent as comma-joined for graph routing
    return {
        "next_agent": pipeline[0] if pipeline else "end",
        "event": state.event.model_copy(
            update={"payload": {**state.event.payload, "_pipeline": pipeline, "_step": 0}}
        ),
        "traces": [
            {
                "step": "supervisor",
                "status": "ok",
                "detail": f"pipeline={pipeline}",
                "latency_ms": 0,
            }
        ],
    }


def advance_pipeline(state: GraphState) -> str:
    """Return next agent name from the stored pipeline."""
    pipeline: list[str] = state.event.payload.get("_pipeline", [])
    step = int(state.event.payload.get("_step", 0))
    nxt = step + 1
    if nxt >= len(pipeline):
        return "end"
    return pipeline[nxt]
