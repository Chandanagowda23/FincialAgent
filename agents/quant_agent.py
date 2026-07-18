"""Quant Agent — deterministic pandas analytics; no LLM in the hot path."""

from __future__ import annotations

import numpy as np
import pandas as pd
import structlog
import yfinance as yf

from config.utils import TimedStep, append_audit
from schemas.state import AgentTrace, GraphState, QuantSignal

logger = structlog.get_logger()

# Z-score threshold for flagging
Z_THRESHOLD = 2.0


def _safe_float(val: object) -> float | None:
    try:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return None
        return float(val)
    except (TypeError, ValueError):
        return None


def _series_z(values: list[float]) -> tuple[float | None, float | None, float | None]:
    """Return (current, prior, z_score) for a series newest-first."""
    if len(values) < 2:
        return (values[0] if values else None, None, None)
    current, prior = values[0], values[1]
    arr = np.array(values[1:], dtype=float)
    if len(arr) < 2 or np.std(arr) == 0:
        delta_z = None
    else:
        delta_z = float((current - np.mean(arr)) / np.std(arr))
    return current, prior, delta_z


def compute_quant_signals(ticker: str) -> list[QuantSignal]:
    t = yf.Ticker(ticker)
    signals: list[QuantSignal] = []

    # Price return anomaly vs trailing volatility
    hist = t.history(period="1y")
    if not hist.empty and len(hist) > 20:
        closes = hist["Close"].pct_change().dropna()
        recent = float(closes.iloc[-5:].sum())  # ~1w return
        mu, sigma = float(closes.mean()), float(closes.std())
        z = (recent - mu * 5) / (sigma * np.sqrt(5)) if sigma > 0 else 0.0
        signals.append(
            QuantSignal(
                ticker=ticker,
                metric="weekly_return",
                current_value=round(recent * 100, 3),
                prior_value=round(float(closes.iloc[-10:-5].sum()) * 100, 3),
                delta_pct=round(recent * 100, 3),
                z_score=round(float(z), 3),
                window="1y_daily",
                is_anomaly=abs(z) >= Z_THRESHOLD,
                notes="5-day cumulative return z-score vs daily return distribution",
            )
        )

    # Quarterly fundamentals from income statement
    try:
        income: pd.DataFrame = t.quarterly_income_stmt
    except Exception as e:  # noqa: BLE001
        logger.warning("income_stmt_failed", ticker=ticker, error=str(e))
        income = pd.DataFrame()

    if not income.empty:
        for metric_key, label in [
            ("Total Revenue", "revenue"),
            ("Gross Profit", "gross_profit"),
            ("Operating Income", "operating_income"),
            ("Net Income", "net_income"),
        ]:
            if metric_key not in income.index:
                # yfinance row names vary; try case-insensitive match
                matches = [i for i in income.index if metric_key.lower() in str(i).lower()]
                if not matches:
                    continue
                metric_key = matches[0]

            row = income.loc[metric_key]
            vals = [_safe_float(v) for v in row.tolist()]
            vals = [v for v in vals if v is not None]
            current, prior, z = _series_z(vals)
            if current is None:
                continue
            delta_pct = None
            if prior and prior != 0:
                delta_pct = round(100.0 * (current - prior) / abs(prior), 3)
            signals.append(
                QuantSignal(
                    ticker=ticker,
                    metric=label,
                    current_value=current,
                    prior_value=prior,
                    delta_pct=delta_pct,
                    z_score=round(z, 3) if z is not None else None,
                    window="trailing_quarters",
                    is_anomaly=z is not None and abs(z) >= Z_THRESHOLD,
                    notes=f"Quarterly {label} vs prior quarters",
                )
            )

        # Margin compression: gross margin = gross / revenue
        if "Total Revenue" in income.index or any(
            "revenue" in str(i).lower() for i in income.index
        ):
            rev_key = (
                "Total Revenue"
                if "Total Revenue" in income.index
                else next(i for i in income.index if "revenue" in str(i).lower())
            )
            gp_candidates = [i for i in income.index if "gross" in str(i).lower()]
            if gp_candidates:
                rev = [_safe_float(v) for v in income.loc[rev_key].tolist()]
                gp = [_safe_float(v) for v in income.loc[gp_candidates[0]].tolist()]
                margins = []
                for r, g in zip(rev, gp):
                    if r and g is not None and r != 0:
                        margins.append(g / r)
                current, prior, z = _series_z(margins)
                if current is not None:
                    delta_pct = (
                        round(100.0 * (current - prior), 3) if prior is not None else None
                    )
                    signals.append(
                        QuantSignal(
                            ticker=ticker,
                            metric="gross_margin",
                            current_value=round(current, 4),
                            prior_value=round(prior, 4) if prior is not None else None,
                            delta_pct=delta_pct,
                            z_score=round(z, 3) if z is not None else None,
                            window="trailing_quarters",
                            is_anomaly=(delta_pct is not None and delta_pct < -2.0)
                            or (z is not None and z <= -Z_THRESHOLD),
                            notes="Gross margin QoQ; flag if drop > 200bps or z<=-2",
                        )
                    )

    return signals


def quant_node(state: GraphState) -> dict:
    ticker = state.event.ticker
    with TimedStep("quant") as timer:
        try:
            signals = compute_quant_signals(ticker)
            append_audit(
                {
                    "agent": "quant",
                    "ticker": ticker,
                    "run_id": state.run_id,
                    "n_signals": len(signals),
                    "n_anomalies": sum(1 for s in signals if s.is_anomaly),
                }
            )
            return {
                "quant_signals": signals,
                "traces": [
                    AgentTrace(
                        step="quant",
                        status="ok",
                        detail=f"signals={len(signals)} anomalies={sum(1 for s in signals if s.is_anomaly)}",
                        latency_ms=timer.elapsed_ms,
                    )
                ],
            }
        except Exception as e:  # noqa: BLE001
            return {
                "errors": [f"quant: {e}"],
                "traces": [
                    AgentTrace(
                        step="quant",
                        status="error",
                        detail=str(e),
                        latency_ms=timer.elapsed_ms,
                    )
                ],
            }
