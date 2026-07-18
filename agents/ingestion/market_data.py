"""Market data ingestion via yfinance — structured fundamentals + price moves."""

from __future__ import annotations

from datetime import date

import pandas as pd
import structlog
import yfinance as yf

from config.utils import append_audit, content_hash
from schemas.documents import Document, DocumentSource

logger = structlog.get_logger()


class MarketDataIngestionAgent:
    """Fetch price history and key fundamentals; emit a Document summary for RAG."""

    def fetch(self, ticker: str, period: str = "1y") -> tuple[Document | None, pd.DataFrame]:
        t = yf.Ticker(ticker)
        hist = t.history(period=period)
        info: dict = {}
        try:
            info = t.info or {}
        except Exception as e:  # noqa: BLE001
            logger.warning("yfinance_info_failed", ticker=ticker, error=str(e))

        if hist.empty:
            logger.warning("no_price_history", ticker=ticker)
            return None, hist

        last = hist.iloc[-1]
        first = hist.iloc[0]
        ret = (float(last["Close"]) - float(first["Close"])) / float(first["Close"]) * 100

        lines = [
            f"Market data snapshot for {ticker.upper()}",
            f"As of: {hist.index[-1].date().isoformat()}",
            f"Last close: {float(last['Close']):.2f}",
            f"{period} return: {ret:.2f}%",
            f"Period high: {float(hist['High'].max()):.2f}",
            f"Period low: {float(hist['Low'].min()):.2f}",
            f"Avg volume: {float(hist['Volume'].mean()):.0f}",
        ]

        for key, label in [
            ("trailingPE", "Trailing P/E"),
            ("forwardPE", "Forward P/E"),
            ("profitMargins", "Profit margin"),
            ("grossMargins", "Gross margin"),
            ("operatingMargins", "Operating margin"),
            ("returnOnEquity", "ROE"),
            ("debtToEquity", "Debt/Equity"),
            ("revenueGrowth", "Revenue growth"),
            ("earningsGrowth", "Earnings growth"),
            ("totalRevenue", "Total revenue"),
            ("freeCashflow", "Free cash flow"),
            ("currentRatio", "Current ratio"),
        ]:
            val = info.get(key)
            if val is not None:
                lines.append(f"{label}: {val}")

        content = "\n".join(lines)
        doc = Document(
            ticker=ticker.upper(),
            source=DocumentSource.MARKET_DATA,
            title=f"{ticker.upper()} market snapshot ({date.today().isoformat()})",
            content=content,
            url=f"https://finance.yahoo.com/quote/{ticker.upper()}",
            filed_at=date.today(),
            content_hash=content_hash(content),
            metadata={"period": period, "return_pct": f"{ret:.2f}"},
        )
        append_audit(
            {
                "agent": "market_data_ingestion",
                "ticker": ticker,
                "doc_id": doc.id,
                "return_pct": ret,
            }
        )
        return doc, hist

    def fetch_financials(self, ticker: str) -> dict[str, pd.DataFrame]:
        t = yf.Ticker(ticker)
        return {
            "income": t.quarterly_income_stmt,
            "balance": t.quarterly_balance_sheet,
            "cashflow": t.quarterly_cashflow,
        }
