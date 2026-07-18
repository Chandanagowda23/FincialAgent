"""Eval metrics — faithfulness proxies, citation accuracy, anomaly precision/recall."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CaseResult:
    case_id: str
    passed: bool
    faithfulness: float
    citation_hit: float
    notes: str = ""
    latency_ms: float = 0.0
    cost_usd: float = 0.0


def keyword_faithfulness(answer: str, expected_contains: list[str]) -> float:
    if not expected_contains:
        return 1.0
    ans = answer.lower()
    hits = sum(1 for k in expected_contains if k.lower() in ans)
    return hits / len(expected_contains)


def citation_accuracy(answer: str, citations: list, must_cite: bool) -> float:
    if not must_cite:
        return 1.0
    if not citations:
        return 0.0
    has_marker = "chunk_id=" in answer or any(c.chunk_id in answer for c in citations)
    return 1.0 if has_marker else 0.5  # partial credit if citations exist but not inlined


def anomaly_prf(y_true: list[bool], y_pred: list[bool]) -> dict[str, float]:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t and p)
    fp = sum(1 for t, p in zip(y_true, y_pred) if not t and p)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t and not p)
    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = (
        2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    )
    return {
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "support": len(y_true),
    }


def aggregate(results: list[CaseResult]) -> dict:
    if not results:
        return {}
    return {
        "n": len(results),
        "pass_rate": round(sum(1 for r in results if r.passed) / len(results), 3),
        "faithfulness_mean": round(sum(r.faithfulness for r in results) / len(results), 3),
        "citation_mean": round(sum(r.citation_hit for r in results) / len(results), 3),
        "latency_p50_ms": sorted(r.latency_ms for r in results)[len(results) // 2],
        "cost_sum_usd": round(sum(r.cost_usd for r in results), 4),
    }
