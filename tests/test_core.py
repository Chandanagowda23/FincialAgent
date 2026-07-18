"""Unit tests — schemas, chunking, quant helpers, confidence gating (no API keys)."""

from __future__ import annotations

from agents.action_agent import action_node
from agents.verifier_agent import _claim_supported_by_citations
from config.settings import get_settings
from rag.chunking import chunk_document
from schemas.documents import Document, DocumentSource
from schemas.state import AnomalyFinding, Claim, EventType, GraphState, WatchlistEvent


def test_chunk_document_overlap():
    doc = Document(
        ticker="AAPL",
        source=DocumentSource.EDGAR,
        title="test",
        content=("Revenue grew. " * 200) + ("Risk factors follow. " * 200),
        content_hash="abc",
    )
    chunks = chunk_document(doc, chunk_size=200, overlap=40)
    assert len(chunks) >= 2
    assert chunks[0].ticker == "AAPL"
    assert chunks[0].chunk_id


def test_claim_requires_citation():
    claim = Claim(text="Revenue was $100B", citation_ids=[], numeric=True)
    assert _claim_supported_by_citations(claim, {"x"}, {"x": "hello"}) is True  # quant numeric w/ empty cites special-cased
    claim2 = Claim(text="CEO resigned", citation_ids=[], numeric=False)
    assert _claim_supported_by_citations(claim2, {"x"}, {"x": "hello"}) is False
    claim3 = Claim(text="CEO resigned", citation_ids=["x"], numeric=False)
    assert _claim_supported_by_citations(claim3, {"x"}, {"x": "CEO resigned yesterday"}) is True


def test_action_confidence_gating(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "agents.action_agent.get_settings",
        lambda: get_settings(),
    )
    settings = get_settings()
    state = GraphState(
        event=WatchlistEvent(ticker="AAPL", event_type=EventType.MANUAL),
        findings=[
            AnomalyFinding(
                ticker="AAPL",
                category="other",
                summary="noise",
                confidence=0.2,
            )
        ],
        verifications=[],
    )
    out = action_node(state)
    assert out["action"].action == "discard"

    state.findings[0].confidence = (settings.human_review_threshold + settings.alert_confidence_threshold) / 2
    from schemas.state import VerificationResult

    state.verifications = [
        VerificationResult(
            finding_id=state.findings[0].finding_id,
            approved=True,
            confidence_adjusted=state.findings[0].confidence,
        )
    ]
    out2 = action_node(state)
    assert out2["action"].action == "human_review"


def test_supervisor_default_route():
    from agents.supervisor import route_event

    state = GraphState(
        event=WatchlistEvent(ticker="MSFT", event_type=EventType.NEW_FILING),
    )
    pipeline = route_event(state)
    assert pipeline[0] == "ingest"
    assert "verifier" in pipeline
    assert pipeline.index("verifier") < pipeline.index("report")


def test_enforce_citations_rejects_invalid_and_missing():
    from agents.report_writer import _enforce_citations

    allowed = {"abc123", "def456"}
    md = "\n".join(
        [
            "Revenue grew 12% [chunk_id=abc123].",
            "EPS was $9.99 [chunk_id=deadbeef].",
            "Margins hit 46% with no cite.",
            "Weekly return z=-2.1 (quant).",
            "Narrative without numbers is fine.",
        ]
    )
    out = _enforce_citations(md, allowed)
    assert "Revenue grew 12%" in out
    assert "invalid citation claim" in out
    assert "uncited numeric claim" in out
    assert "Weekly return z=-2.1" in out
    assert "Narrative without numbers is fine." in out
    assert "$9.99" not in out or "removed" in out
    assert "Margins hit 46%" not in out or "removed" in out
