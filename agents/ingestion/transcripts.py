"""Earnings call transcript ingestion — fixture fallback + optional FMP API."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import structlog

from config.settings import get_settings
from config.utils import append_audit, content_hash
from schemas.documents import Document, DocumentSource

logger = structlog.get_logger()

FIXTURES = Path(__file__).resolve().parents[2] / "data" / "fixtures" / "transcripts"


class TranscriptIngestionAgent:
    """
    Load transcripts from:
    1. Local fixtures (demo / offline)
    2. Financial Modeling Prep free tier if FMP_API_KEY is set
    """

    def fetch(self, ticker: str, limit: int = 2) -> list[Document]:
        docs = self._from_fixtures(ticker, limit)
        if docs:
            return docs
        settings = get_settings()
        fmp_key = getattr(settings, "fmp_api_key", "") or ""
        if fmp_key:
            return self._from_fmp(ticker, fmp_key, limit)
        logger.info("transcript_ingest_skipped", ticker=ticker, reason="no_fixture_or_fmp_key")
        return []

    def _from_fixtures(self, ticker: str, limit: int) -> list[Document]:
        path = FIXTURES / f"{ticker.upper()}.json"
        if not path.exists():
            return []
        payload = json.loads(path.read_text(encoding="utf-8"))
        items = payload if isinstance(payload, list) else [payload]
        docs: list[Document] = []
        for item in items[:limit]:
            text = item.get("content") or item.get("transcript") or ""
            if len(text) < 100:
                continue
            doc = Document(
                ticker=ticker.upper(),
                source=DocumentSource.TRANSCRIPT,
                title=item.get("title") or f"{ticker.upper()} earnings transcript",
                content=text[:80_000],
                url=item.get("url"),
                section="transcript",
                content_hash=content_hash(text[:80_000]),
                metadata={"quarter": str(item.get("quarter", "")), "year": str(item.get("year", ""))},
            )
            docs.append(doc)
            append_audit(
                {
                    "agent": "transcript_ingestion",
                    "ticker": ticker,
                    "doc_id": doc.id,
                    "source": "fixture",
                }
            )
        return docs

    def _from_fmp(self, ticker: str, api_key: str, limit: int) -> list[Document]:
        url = f"https://financialmodelingprep.com/api/v3/earning_call_transcript/{ticker}"
        try:
            resp = httpx.get(url, params={"apikey": api_key}, timeout=30.0)
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPError as e:
            logger.warning("fmp_transcript_failed", ticker=ticker, error=str(e))
            return []

        docs: list[Document] = []
        for item in (data if isinstance(data, list) else [])[:limit]:
            text = item.get("content") or ""
            if len(text) < 100:
                continue
            title = f"{ticker.upper()} transcript {item.get('quarter', '')} {item.get('year', '')}"
            docs.append(
                Document(
                    ticker=ticker.upper(),
                    source=DocumentSource.TRANSCRIPT,
                    title=title.strip(),
                    content=text[:80_000],
                    url=None,
                    section="transcript",
                    content_hash=content_hash(text[:80_000]),
                    metadata={
                        "quarter": str(item.get("quarter", "")),
                        "year": str(item.get("year", "")),
                        "source": "fmp",
                    },
                )
            )
        return docs

    def from_text(
        self,
        ticker: str,
        title: str,
        text: str,
        url: str | None = None,
    ) -> Document:
        return Document(
            ticker=ticker.upper(),
            source=DocumentSource.TRANSCRIPT,
            title=title,
            content=text,
            url=url,
            section="transcript",
            content_hash=content_hash(text),
        )
