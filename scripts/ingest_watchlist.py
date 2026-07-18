#!/usr/bin/env python3
"""CLI: ingest watchlist into Chroma without running full agent graph."""

from __future__ import annotations

import argparse

from agents.ingestion.edgar import EdgarIngestionAgent
from agents.ingestion.market_data import MarketDataIngestionAgent
from config.settings import get_settings
from rag.indexing import VectorIndexer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", action="append", dest="tickers")
    parser.add_argument("--filing-limit", type=int, default=3)
    args = parser.parse_args()

    tickers = [t.upper() for t in (args.tickers or get_settings().tickers)]
    edgar = EdgarIngestionAgent()
    market = MarketDataIngestionAgent()
    indexer = VectorIndexer()

    try:
        for ticker in tickers:
            print(f"Ingesting {ticker}...")
            docs = edgar.fetch_recent_filings(ticker, limit=args.filing_limit)
            mdoc, _ = market.fetch(ticker)
            if mdoc:
                docs.append(mdoc)
            n = indexer.index_documents(docs)
            print(f"  {len(docs)} docs → {n} new chunks")
    finally:
        edgar.close()


if __name__ == "__main__":
    main()
