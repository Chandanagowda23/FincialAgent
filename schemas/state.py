"""Typed LangGraph state — Pydantic models between nodes, not raw strings."""

from datetime import datetime
from enum import Enum
from typing import Annotated, Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field


class EventType(str, Enum):
    NEW_FILING = "new_filing"
    PRICE_MOVE = "price_move"
    SCHEDULED_DIGEST = "scheduled_digest"
    MANUAL = "manual"


class WatchlistEvent(BaseModel):
    event_id: str = Field(default_factory=lambda: str(uuid4()))
    ticker: str
    event_type: EventType
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.utcnow)


class Citation(BaseModel):
    chunk_id: str
    doc_id: str
    ticker: str
    excerpt: str
    url: str | None = None
    filing_type: str | None = None
    section: str | None = None
    score: float | None = None


class QuantSignal(BaseModel):
    ticker: str
    metric: str
    current_value: float
    prior_value: float | None = None
    delta_pct: float | None = None
    z_score: float | None = None
    window: str = "trailing_4q"
    is_anomaly: bool = False
    notes: str = ""


class Claim(BaseModel):
    """Atomic factual claim that must be grounded in a citation."""

    claim_id: str = Field(default_factory=lambda: str(uuid4()))
    text: str
    citation_ids: list[str] = Field(default_factory=list)
    numeric: bool = False
    verified: bool | None = None
    verification_notes: str = ""


class AnomalyFinding(BaseModel):
    finding_id: str = Field(default_factory=lambda: str(uuid4()))
    ticker: str
    category: Literal[
        "guidance_cut",
        "margin_compression",
        "debt_covenant",
        "insider_sale",
        "revenue_miss",
        "other",
    ]
    summary: str
    confidence: float = Field(ge=0.0, le=1.0)
    claims: list[Claim] = Field(default_factory=list)
    quant_signal_ids: list[str] = Field(default_factory=list)
    materiality: Literal["low", "medium", "high"] = "medium"


class VerificationResult(BaseModel):
    finding_id: str
    approved: bool
    confidence_adjusted: float
    unsupported_claims: list[str] = Field(default_factory=list)
    notes: str = ""


class Memo(BaseModel):
    memo_id: str = Field(default_factory=lambda: str(uuid4()))
    ticker: str
    title: str
    markdown: str
    citations: list[Citation] = Field(default_factory=list)
    findings: list[AnomalyFinding] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=datetime.utcnow)
    model_used: str = ""
    estimated_cost_usd: float = 0.0


class ActionDecision(BaseModel):
    action: Literal["alert", "human_review", "discard"]
    reason: str
    channels: list[str] = Field(default_factory=list)
    dispatched: bool = False


class CostRecord(BaseModel):
    step: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    baseline_cost_usd: float = 0.0  # if strong model were used


class AgentTrace(BaseModel):
    step: str
    status: Literal["ok", "retry", "error", "skipped"]
    detail: str = ""
    latency_ms: float = 0.0
    timestamp: datetime = Field(default_factory=datetime.utcnow)


def _extend_list(left: list, right: list) -> list:
    return left + right


class GraphState(BaseModel):
    """Shared typed state passed through the LangGraph supervisor."""

    run_id: str = Field(default_factory=lambda: str(uuid4()))
    event: WatchlistEvent
    documents: list = Field(default_factory=list)
    citations: Annotated[list[Citation], _extend_list] = Field(default_factory=list)
    research_summary: str = ""
    quant_signals: list[QuantSignal] = Field(default_factory=list)
    findings: list[AnomalyFinding] = Field(default_factory=list)
    verifications: list[VerificationResult] = Field(default_factory=list)
    memo: Memo | None = None
    action: ActionDecision | None = None
    costs: Annotated[list[CostRecord], _extend_list] = Field(default_factory=list)
    traces: Annotated[list[AgentTrace], _extend_list] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    next_agent: str | None = None

    @property
    def total_cost_usd(self) -> float:
        return sum(c.cost_usd for c in self.costs)

    @property
    def baseline_cost_usd(self) -> float:
        return sum(c.baseline_cost_usd for c in self.costs)

    @property
    def cost_savings_pct(self) -> float | None:
        if self.baseline_cost_usd <= 0:
            return None
        return round(100.0 * (1 - self.total_cost_usd / self.baseline_cost_usd), 1)
