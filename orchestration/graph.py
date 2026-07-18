"""LangGraph orchestration — supervisor pattern with typed GraphState."""

from __future__ import annotations

import time
from typing import Any, Literal

from langgraph.graph import END, StateGraph

from agents.action_agent import action_node
from agents.anomaly_agent import anomaly_node
from agents.ingestion_node import ingest_node
from agents.quant_agent import quant_node
from agents.report_writer import report_writer_node
from agents.research_agent import research_node
from agents.supervisor import supervisor_node
from agents.verifier_agent import verifier_node
from observability.metrics import record_run
from schemas.state import EventType, GraphState, WatchlistEvent
from store.memos import save_run

_ROUTE_MAP = {
    "ingest": "ingest",
    "research": "research",
    "quant": "quant",
    "anomaly": "anomaly",
    "verifier": "verifier",
    "report": "report",
    "action": "action",
    "end": END,
}


def _bump_step(state: GraphState) -> dict:
    step = int(state.event.payload.get("_step", 0))
    pipeline = state.event.payload.get("_pipeline", [])
    new_step = step + 1
    next_agent = pipeline[new_step] if new_step < len(pipeline) else "end"
    return {
        "event": state.event.model_copy(
            update={"payload": {**state.event.payload, "_step": new_step}}
        ),
        "next_agent": next_agent,
    }


def _wrap(fn):  # noqa: ANN001
    """Run agent node then advance pipeline pointer."""

    def _inner(state: GraphState) -> dict:
        result = fn(state)
        bumped = _bump_step(state)
        merged = {**result, **{k: v for k, v in bumped.items() if k != "event"}}
        if "event" in result:
            merged["event"] = result["event"]
        else:
            merged["event"] = bumped["event"]
        return merged

    return _inner


def _route(
    state: GraphState,
) -> Literal["ingest", "research", "quant", "anomaly", "verifier", "report", "action", "end"]:
    nxt = state.next_agent or "end"
    if nxt not in {
        "ingest",
        "research",
        "quant",
        "anomaly",
        "verifier",
        "report",
        "action",
    }:
        return "end"
    return nxt  # type: ignore[return-value]


def build_graph():
    g: StateGraph = StateGraph(GraphState)

    g.add_node("supervisor", supervisor_node)
    g.add_node("ingest", _wrap(ingest_node))
    g.add_node("research", _wrap(research_node))
    g.add_node("quant", _wrap(quant_node))
    g.add_node("anomaly", _wrap(anomaly_node))
    g.add_node("verifier", _wrap(verifier_node))
    g.add_node("report", _wrap(report_writer_node))
    g.add_node("action", _wrap(action_node))

    g.set_entry_point("supervisor")
    g.add_conditional_edges("supervisor", _route, _ROUTE_MAP)
    for node in ("ingest", "research", "quant", "anomaly", "verifier", "report", "action"):
        g.add_conditional_edges(node, _route, _ROUTE_MAP)

    return g.compile()


def run_pipeline(
    ticker: str,
    event_type: EventType = EventType.SCHEDULED_DIGEST,
    payload: dict[str, Any] | None = None,
) -> GraphState:
    """Convenience entrypoint for CLI / API / scheduler."""
    graph = build_graph()
    initial = GraphState(
        event=WatchlistEvent(
            ticker=ticker.upper(),
            event_type=event_type,
            payload=payload or {},
        )
    )
    t0 = time.perf_counter()
    result = graph.invoke(initial)
    state = result if isinstance(result, GraphState) else GraphState.model_validate(result)
    latency = time.perf_counter() - t0

    save_run(state)
    record_run(
        ticker=state.event.ticker,
        action=state.action.action if state.action else "none",
        status="error" if state.errors else "ok",
        latency_s=latency,
        cost_usd=state.total_cost_usd,
        savings_pct=state.cost_savings_pct,
        findings=state.findings,
        errors=state.errors,
        unsupported_claims=sum(len(v.unsupported_claims) for v in state.verifications),
    )
    return state
