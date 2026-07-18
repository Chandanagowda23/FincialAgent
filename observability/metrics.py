"""Prometheus metrics for FinOps Sentinel runs."""

from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

PIPELINE_RUNS = Counter(
    "finops_pipeline_runs_total",
    "Total pipeline runs",
    ["ticker", "action", "status"],
)
AGENT_ERRORS = Counter(
    "finops_agent_errors_total",
    "Agent step errors",
    ["step"],
)
PIPELINE_LATENCY = Histogram(
    "finops_pipeline_latency_seconds",
    "End-to-end pipeline latency",
    buckets=(5, 15, 30, 60, 120, 300, 600),
)
PIPELINE_COST = Histogram(
    "finops_pipeline_cost_usd",
    "Estimated USD cost per run",
    buckets=(0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0),
)
COST_SAVINGS = Gauge(
    "finops_cost_savings_pct",
    "Latest dual-LLM cost savings vs all-strong baseline",
)
FINDINGS = Counter(
    "finops_findings_total",
    "Anomaly findings produced",
    ["ticker", "category"],
)
ALERTS = Counter(
    "finops_alerts_total",
    "Action decisions",
    ["action"],
)

HALLUCINATION_FLAGS = Counter(
    "finops_hallucination_flags_total",
    "Detected hallucination-related events",
    ["type"],
)


def record_run(
    *,
    ticker: str,
    action: str,
    status: str,
    latency_s: float,
    cost_usd: float,
    savings_pct: float | None,
    findings: list,
    errors: list[str],
    unsupported_claims: int = 0,
) -> None:
    PIPELINE_RUNS.labels(ticker=ticker, action=action or "none", status=status).inc()
    PIPELINE_LATENCY.observe(latency_s)
    PIPELINE_COST.observe(cost_usd)
    if savings_pct is not None:
        COST_SAVINGS.set(savings_pct)
    ALERTS.labels(action=action or "none").inc()
    HALLUCINATION_FLAGS.labels(type="unsupported_claims").inc(unsupported_claims)
    for f in findings:
        cat = getattr(f, "category", None) or (f.get("category") if isinstance(f, dict) else "other")
        FINDINGS.labels(ticker=ticker, category=str(cat)).inc()
    for err in errors:
        step = err.split(":", 1)[0].strip() if ":" in err else "unknown"
        AGENT_ERRORS.labels(step=step).inc()


def metrics_response() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST
