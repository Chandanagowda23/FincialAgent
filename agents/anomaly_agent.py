"""Anomaly / Reasoning Agent — dual-LLM: fast extract, strong synthesize."""

from __future__ import annotations

from pydantic import BaseModel, Field

from config.settings import get_settings
from config.utils import TimedStep, append_audit, estimate_cost, get_llm, structured_invoke
from schemas.state import AgentTrace, AnomalyFinding, GraphState, QuantSignal


class FirstPassExtraction(BaseModel):
    candidate_categories: list[str] = Field(default_factory=list)
    key_phrases: list[str] = Field(default_factory=list)
    relevant_quant_metrics: list[str] = Field(default_factory=list)


class AnomalyBundle(BaseModel):
    findings: list[AnomalyFinding] = Field(default_factory=list)


def _format_quant(signals: list[QuantSignal]) -> str:
    if not signals:
        return "No quant signals."
    lines = []
    for s in signals:
        flag = "ANOMALY" if s.is_anomaly else "ok"
        lines.append(
            f"- [{flag}] {s.metric}: current={s.current_value} prior={s.prior_value} "
            f"delta_pct={s.delta_pct} z={s.z_score} ({s.notes})"
        )
    return "\n".join(lines)


def anomaly_node(state: GraphState) -> dict:
    settings = get_settings()
    ticker = state.event.ticker
    costs = []

    with TimedStep("anomaly") as timer:
        try:
            # --- Fast tier: classify / extract ---
            fast = get_llm("fast")
            extract_prompt = f"""Classify potential material anomalies for {ticker}.
Research summary:
{state.research_summary}

Quant signals:
{_format_quant(state.quant_signals)}

Categories: guidance_cut, margin_compression, debt_covenant, insider_sale, revenue_miss, other
"""
            first = structured_invoke(fast, FirstPassExtraction, extract_prompt)
            c1 = estimate_cost(settings.fast_model, len(extract_prompt) // 4, 200)
            c1.step = "anomaly_extract"
            costs.append(c1)

            # --- Strong tier: materiality + confidence ---
            strong = get_llm("strong")
            cite_block = "\n".join(
                f"- {c.chunk_id}: {c.excerpt[:300]}" for c in state.citations[:8]
            )
            synth_prompt = f"""You are a senior equity analyst assessing materiality.
Ticker: {ticker}
First-pass hints: {first.model_dump()}
Research summary: {state.research_summary}
Quant signals:
{_format_quant(state.quant_signals)}
Available citations (use chunk_ids in claims):
{cite_block}

Produce 0-3 AnomalyFindings. Rules:
- confidence in [0,1]; only high materiality if evidence is clear
- EVERY claim must include citation_ids from the list above OR be purely quantitative
  (for pure quant claims, set citation_ids=[] and mention the metric name in text)
- Prefer fewer, higher-quality findings over speculative ones
- If nothing material, return an empty findings list
"""
            bundle = structured_invoke(strong, AnomalyBundle, synth_prompt)
            c2 = estimate_cost(settings.strong_model, len(synth_prompt) // 4, 400)
            c2.step = "anomaly_synthesize"
            costs.append(c2)

            # Attach quant signal references
            anomaly_metrics = {s.metric for s in state.quant_signals if s.is_anomaly}
            for f in bundle.findings:
                f.ticker = ticker
                if not f.quant_signal_ids and anomaly_metrics:
                    f.quant_signal_ids = list(anomaly_metrics)[:3]

            append_audit(
                {
                    "agent": "anomaly",
                    "ticker": ticker,
                    "run_id": state.run_id,
                    "n_findings": len(bundle.findings),
                    "categories": first.candidate_categories,
                }
            )

            return {
                "findings": bundle.findings,
                "costs": costs,
                "traces": [
                    AgentTrace(
                        step="anomaly",
                        status="ok",
                        detail=f"findings={len(bundle.findings)} hints={first.candidate_categories}",
                        latency_ms=timer.elapsed_ms,
                    )
                ],
            }
        except Exception as e:  # noqa: BLE001
            return {
                "errors": [f"anomaly: {e}"],
                "costs": costs,
                "traces": [
                    AgentTrace(
                        step="anomaly",
                        status="error",
                        detail=str(e),
                        latency_ms=timer.elapsed_ms,
                    )
                ],
            }
