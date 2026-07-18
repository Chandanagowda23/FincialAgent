"""Unit tests — schemas, chunking, quant helpers, confidence gating (no API keys)."""

from __future__ import annotations

from agents.action_agent import action_node
from agents.report_writer import MemoDraft, report_writer_node
from agents.verifier_agent import _has_valid_citation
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
    assert _has_valid_citation(claim, {"x"}) is False
    claim2 = Claim(text="CEO resigned", citation_ids=[], numeric=False)
    assert _has_valid_citation(claim2, {"x"}) is False
    claim3 = Claim(text="CEO resigned", citation_ids=["x"], numeric=False)
    assert _has_valid_citation(claim3, {"x"}) is True


def test_verifier_filters_invalid_citations(monkeypatch):
    from agents.verifier_agent import VerifierOutput, ClaimCheck, verifier_node
    from observability.metrics import HALLUCINATION_FLAGS

    monkeypatch.setattr(
        "agents.verifier_agent.get_llm",
        lambda tier="strong": object(),
    )

    def fake_structured_invoke(llm, schema, prompt, *, max_retries=2):
        return VerifierOutput(
            checks=[
                ClaimCheck(
                    claim_id=valid.claim_id,
                    supported=True,
                    reason="supported",
                )
            ],
            overall_notes="validated",
        )

    monkeypatch.setattr("agents.verifier_agent.structured_invoke", fake_structured_invoke)

    valid = Claim(text="Valid claim", citation_ids=["good"], numeric=False)
    invalid = Claim(text="Invalid claim", citation_ids=["bad"], numeric=False)
    state = GraphState(
        event=WatchlistEvent(ticker="AAPL", event_type=EventType.MANUAL),
        citations=[
            {
                "chunk_id": "good",
                "doc_id": "doc",
                "ticker": "AAPL",
                "excerpt": "Valid excerpt",
                "url": "https://example.com",
                "filing_type": "10-K",
            }
        ],
        findings=[
            AnomalyFinding(
                ticker="AAPL",
                category="other",
                summary="some issue",
                confidence=0.8,
                claims=[invalid, valid],
            )
        ],
    )

    # Ensure unsupported claims are counted and dropped before the verifier LLM call.
    out = verifier_node(state)
    assert len(out["findings"]) == 1
    assert out["findings"][0].claims[0].claim_id == valid.claim_id
    assert out["verifications"][0].unsupported_claims == [invalid.claim_id]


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


def test_report_writer_keeps_only_valid_cited_numbers(monkeypatch):
    monkeypatch.setattr(
        "agents.report_writer.get_llm",
        lambda tier="strong": object(),
    )
    monkeypatch.setattr("agents.report_writer.append_audit", lambda *_: None)

    def fake_structured_invoke(llm, schema, prompt, *, max_retries=2):
        return MemoDraft(
            title="AAPL Quick Note",
            markdown="\n".join(
                [
                    "Revenue grew 12% [chunk_id=good].",
                    "EPS was $9.99 [chunk_id=bad].",
                    "Margins hit 46% with no cite.",
                    "Narrative summary with no numbers is fine.",
                ]
            ),
        )

    monkeypatch.setattr("agents.report_writer.structured_invoke", fake_structured_invoke)

    state = GraphState(
        event=WatchlistEvent(ticker="AAPL", event_type=EventType.MANUAL),
        citations=[
            {
                "chunk_id": "good",
                "doc_id": "doc1",
                "ticker": "AAPL",
                "excerpt": "Revenue grew strongly.",
                "url": "https://example.com",
                "filing_type": "10-K",
            }
        ],
        research_summary="AAPL outlook remains resilient.",
        findings=[],
    )

    out = report_writer_node(state)
    memo = out["memo"]
    assert memo.title == "AAPL Quick Note"
    assert "Revenue grew 12% [chunk_id=good]." in memo.markdown
    assert "<!-- removed invalid citation claim: EPS was $9.99 [chunk_id=bad]. -->" in memo.markdown
    assert "<!-- removed uncited numeric claim: Margins hit 46% with no cite. -->" in memo.markdown
    assert "Narrative summary with no numbers is fine." in memo.markdown
