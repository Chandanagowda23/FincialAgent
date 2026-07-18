"""Ingestion node — EDGAR + market data + transcripts into vector store (idempotent)."""

from __future__ import annotations

from agents.ingestion.edgar import EdgarIngestionAgent
from agents.ingestion.market_data import MarketDataIngestionAgent
from agents.ingestion.transcripts import TranscriptIngestionAgent
from config.utils import TimedStep, append_audit
from rag.indexing import VectorIndexer
from schemas.state import AgentTrace, GraphState


def ingest_node(state: GraphState) -> dict:
    ticker = state.event.ticker
    with TimedStep("ingest") as timer:
        docs = []
        try:
            edgar = EdgarIngestionAgent()
            try:
                limit = int(state.event.payload.get("filing_limit", 3))
                docs.extend(edgar.fetch_recent_filings(ticker, limit=limit))
            finally:
                edgar.close()

            market = MarketDataIngestionAgent()
            mdoc, _ = market.fetch(ticker)
            if mdoc:
                docs.append(mdoc)

            transcripts = TranscriptIngestionAgent().fetch(ticker, limit=1)
            docs.extend(transcripts)

            indexer = VectorIndexer()
            n_chunks = indexer.index_documents(docs)

            append_audit(
                {
                    "agent": "ingest",
                    "run_id": state.run_id,
                    "ticker": ticker,
                    "n_docs": len(docs),
                    "n_chunks": n_chunks,
                }
            )
            return {
                "documents": docs,
                "traces": [
                    AgentTrace(
                        step="ingest",
                        status="ok",
                        detail=f"docs={len(docs)} chunks={n_chunks}",
                        latency_ms=timer.elapsed_ms,
                    )
                ],
            }
        except Exception as e:  # noqa: BLE001
            return {
                "errors": [f"ingest: {e}"],
                "traces": [
                    AgentTrace(
                        step="ingest",
                        status="error",
                        detail=str(e),
                        latency_ms=timer.elapsed_ms,
                    )
                ],
            }
