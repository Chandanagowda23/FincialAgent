#!/usr/bin/env python3
"""CLI: run the full pipeline for one ticker or the whole watchlist."""

from __future__ import annotations

import argparse
import sys

from config.settings import get_settings
from orchestration.graph import run_pipeline
from schemas.state import EventType


def main() -> None:
    parser = argparse.ArgumentParser(description="FinOps Sentinel pipeline runner")
    parser.add_argument("--ticker", help="Single ticker (default: full watchlist)")
    parser.add_argument(
        "--event",
        default="scheduled_digest",
        choices=[e.value for e in EventType],
    )
    parser.add_argument("--query", default=None)
    parser.add_argument("--filing-limit", type=int, default=2)
    parser.add_argument("--json", action="store_true", help="Print full state as JSON")
    args = parser.parse_args()

    settings = get_settings()
    if not settings.openai_api_key:
        print("ERROR: Set OPENAI_API_KEY in .env", file=sys.stderr)
        sys.exit(1)

    tickers = [args.ticker.upper()] if args.ticker else settings.tickers
    for ticker in tickers:
        print(f"\n=== Running {ticker} ===")
        payload = {"filing_limit": args.filing_limit}
        if args.query:
            payload["query"] = args.query
        state = run_pipeline(ticker, EventType(args.event), payload)
        if args.json:
            print(state.model_dump_json(indent=2))
        else:
            print(f"run_id={state.run_id}")
            print(f"action={state.action.action if state.action else None}")
            print(f"findings={len(state.findings)}")
            print(f"cost_usd={state.total_cost_usd:.4f} savings={state.cost_savings_pct}%")
            if state.memo:
                print(f"\n# {state.memo.title}\n")
                print(state.memo.markdown[:3000])
            if state.errors:
                print("errors:", state.errors)


if __name__ == "__main__":
    main()
