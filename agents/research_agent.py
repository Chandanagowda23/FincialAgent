"""Research Agent — RAG retrieval + grounded synthesis with citations."""

from __future__ import annotations

from pydantic import BaseModel, Field

from config.settings import get_settings
from config.utils import TimedStep, append_audit, estimate_cost, get_llm, structured_invoke
from rag.retrieval import Retriever
from schemas.state import AgentTrace, Citation, Claim, GraphState


class ResearchOutput(BaseModel):
    summary: str = Field(description="Grounded summary of what changed / what matters")
    claims: list[Claim] = Field(default_factory=list)
    cited_chunk_ids: list[str] = Field(default_factory=list)


def research_node(state: GraphState) -> dict:
    settings = get_settings()
    ticker = state.event.ticker
    query = state.event.payload.get(
        "query",
        f"What material changes, risks, guidance, or financial trends appear for {ticker} "
        f"in the latest filings and market data?",
    )

    with TimedStep("research") as timer:
        retriever = Retriever()
        citations = retriever.retrieve(query, ticker=ticker, k=8)
        context = retriever.format_context(citations)

        if not citations:
            return {
                "research_summary": f"No indexed documents found for {ticker}. Run ingestion first.",
                "citations": [],
                "traces": [
                    AgentTrace(
                        step="research",
                        status="skipped",
                        detail="empty_retrieval",
                        latency_ms=timer.elapsed_ms,
                    )
                ],
            }

        llm = get_llm("fast")
        prompt = f"""You are a financial research analyst. Answer ONLY from the retrieved context.
Rules:
- Every factual claim MUST include at least one cited_chunk_id from the context.
- If the context does not support a claim, omit it (no source, no claim).
- Prefer concrete numbers, guidance language, and risk factors.

Ticker: {ticker}
Question: {query}

Retrieved context:
{context}
"""
        try:
            out = structured_invoke(llm, ResearchOutput, prompt)
            # Enforce: drop claims without citations
            grounded = [c for c in out.claims if c.citation_ids]
            for c in grounded:
                c.citation_ids = [cid for cid in c.citation_ids if any(x.chunk_id == cid for x in citations)]
            grounded = [c for c in grounded if c.citation_ids]

            cited_ids = set(out.cited_chunk_ids) | {
                cid for c in grounded for cid in c.citation_ids
            }
            used: list[Citation] = [c for c in citations if c.chunk_id in cited_ids] or citations[:4]

            # Rough token estimate for cost tracking
            approx_in = len(prompt) // 4
            approx_out = len(out.summary) // 4
            cost = estimate_cost(settings.fast_model, approx_in, approx_out)
            cost.step = "research"

            append_audit(
                {
                    "agent": "research",
                    "ticker": ticker,
                    "run_id": state.run_id,
                    "n_citations": len(used),
                    "n_claims": len(grounded),
                }
            )

            return {
                "research_summary": out.summary,
                "citations": used,
                "costs": [cost],
                "traces": [
                    AgentTrace(
                        step="research",
                        status="ok",
                        detail=f"claims={len(grounded)} citations={len(used)}",
                        latency_ms=timer.elapsed_ms,
                    )
                ],
            }
        except Exception as e:  # noqa: BLE001
            return {
                "errors": [f"research: {e}"],
                "traces": [
                    AgentTrace(
                        step="research",
                        status="error",
                        detail=str(e),
                        latency_ms=timer.elapsed_ms,
                    )
                ],
            }
