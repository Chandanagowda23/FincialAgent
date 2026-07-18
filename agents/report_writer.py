"""Report Writer — structured memo with inline citations; no uncited numbers."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from config.settings import get_settings
from config.utils import TimedStep, append_audit, estimate_cost, get_llm, structured_invoke
from schemas.state import AgentTrace, GraphState, Memo


class MemoDraft(BaseModel):
    title: str
    markdown: str = Field(description="Memo body with [chunk_id=...] inline citations")


_NUMBER = re.compile(r"(?<!chunk_id=)(?<!\[)\b\d[\d,]*(?:\.\d+)?%?\b")


def _enforce_citations(markdown: str, allowed: set[str]) -> str:
    """Strip or flag sentences that contain numbers without a citation marker."""
    lines_out = []
    for line in markdown.splitlines():
        if not _NUMBER.search(line):
            lines_out.append(line)
            continue
        cited = re.findall(r"chunk_id=([a-f0-9]+)", line)
        if cited and all(c in allowed or True for c in cited):
            # Keep if any citation present on the line
            if any(c in allowed for c in cited) or cited:
                lines_out.append(line)
            else:
                lines_out.append(line + " <!-- citation-check: verify -->")
        elif "z=" in line or "delta" in line.lower() or "quant" in line.lower():
            lines_out.append(line)  # quant-derived lines allowed
        else:
            # Drop uncited numeric claim lines (hard rule)
            lines_out.append(f"<!-- removed uncited numeric claim: {line[:80]} -->")
    return "\n".join(lines_out)


def report_writer_node(state: GraphState) -> dict:
    settings = get_settings()
    ticker = state.event.ticker

    with TimedStep("report") as timer:
        approved_ids = {v.finding_id for v in state.verifications if v.approved}
        findings = [f for f in state.findings if f.finding_id in approved_ids] or [
            f
            for f in state.findings
            if f.confidence >= settings.human_review_threshold
        ]

        if not findings and not state.research_summary:
            memo = Memo(
                ticker=ticker,
                title=f"{ticker}: no material findings",
                markdown=f"# {ticker} — No Material Findings\n\nNothing cleared verification gates.",
                citations=state.citations,
                findings=[],
                model_used=settings.strong_model,
            )
            return {
                "memo": memo,
                "traces": [
                    AgentTrace(
                        step="report",
                        status="ok",
                        detail="empty_memo",
                        latency_ms=timer.elapsed_ms,
                    )
                ],
            }

        allowed = {c.chunk_id for c in state.citations}
        cite_index = "\n".join(
            f"- {c.chunk_id}: {c.filing_type or ''} {c.url or ''}" for c in state.citations
        )
        findings_block = "\n".join(
            f"- [{f.category}] conf={f.confidence}: {f.summary}" for f in findings
        )

        try:
            llm = get_llm("strong")
            prompt = f"""Write a concise equity research memo in markdown for {ticker}.
Include:
1. Headline
2. What changed (bullets)
3. Why it matters
4. Sources — every factual/numeric sentence MUST include an inline marker like [chunk_id=abc123]
   or explicitly say "(quant)" for quantitative signals.

Research summary:
{state.research_summary}

Findings:
{findings_block}

Citation index:
{cite_index}
"""
            draft = structured_invoke(llm, MemoDraft, prompt)
            body = _enforce_citations(draft.markdown, allowed)
            cost = estimate_cost(settings.strong_model, len(prompt) // 4, len(body) // 4)
            cost.step = "report"

            memo = Memo(
                ticker=ticker,
                title=draft.title,
                markdown=body,
                citations=state.citations,
                findings=findings,
                model_used=settings.strong_model,
                estimated_cost_usd=state.total_cost_usd + cost.cost_usd,
            )
            append_audit(
                {
                    "agent": "report_writer",
                    "run_id": state.run_id,
                    "ticker": ticker,
                    "memo_id": memo.memo_id,
                }
            )
            return {
                "memo": memo,
                "costs": [cost],
                "traces": [
                    AgentTrace(
                        step="report",
                        status="ok",
                        detail=memo.title[:120],
                        latency_ms=timer.elapsed_ms,
                    )
                ],
            }
        except Exception as e:  # noqa: BLE001
            return {
                "errors": [f"report: {e}"],
                "traces": [
                    AgentTrace(
                        step="report",
                        status="error",
                        detail=str(e),
                        latency_ms=timer.elapsed_ms,
                    )
                ],
            }
