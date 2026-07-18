"""Tests for section splitting and memo persistence."""

from __future__ import annotations

from datetime import date

from rag.sections import split_filing_into_sections
from schemas.documents import FilingType
from schemas.state import EventType, GraphState, Memo, WatchlistEvent
from store.memos import get_run, list_runs, save_run


def test_split_filing_sections():
    text = (
        "ITEM 1. BUSINESS Apple designs hardware. "
        + ("x " * 200)
        + "ITEM 1A. RISK FACTORS Competition and supply chain. "
        + ("y " * 200)
        + "ITEM 7. MANAGEMENT'S DISCUSSION AND ANALYSIS Revenue grew. "
        + ("z " * 200)
        + "SIGNATURES"
    )
    docs = split_filing_into_sections(
        text,
        ticker="AAPL",
        filing_type=FilingType.TEN_K,
        title="AAPL 10-K",
        url="https://example.com",
        filed_at=date(2025, 1, 1),
    )
    assert len(docs) >= 2
    sections = {d.section for d in docs}
    assert "item_1a_risk_factors" in sections or "item_7_mda" in sections


def test_save_and_list_run(tmp_path, monkeypatch):
    monkeypatch.setattr("store.memos.MEMO_DIR", tmp_path)
    state = GraphState(
        event=WatchlistEvent(ticker="AAPL", event_type=EventType.MANUAL),
        memo=Memo(ticker="AAPL", title="Test memo", markdown="# hi"),
    )
    path = save_run(state)
    assert path.exists()
    assert get_run(state.run_id)["memo_title"] == "Test memo"
    assert list_runs(limit=5)[0]["run_id"] == state.run_id
