"""SEC EDGAR ingestion — idempotent via content hash."""

from __future__ import annotations

import re
from datetime import date

import httpx
import structlog

from config.settings import get_settings
from config.utils import append_audit
from schemas.documents import Document, FilingType

logger = structlog.get_logger()

SEC_SUBMISSIONS = "https://data.sec.gov/submissions/CIK{cik}.json"
SEC_TICKERS = "https://www.sec.gov/files/company_tickers.json"
SEC_ARCHIVES = "https://www.sec.gov/Archives/edgar/data"

FILING_MAP = {
    "10-K": FilingType.TEN_K,
    "10-Q": FilingType.TEN_Q,
    "8-K": FilingType.EIGHT_K,
}


class EdgarIngestionAgent:
    """Pull recent 10-K / 10-Q / 8-K filings for a ticker and normalize to Document."""

    SUPPORTED = {"10-K", "10-Q", "8-K"}

    def __init__(self, client: httpx.Client | None = None):
        self.settings = get_settings()
        self._client = client
        self._ticker_cik: dict[str, str] | None = None

    def _headers(self) -> dict[str, str]:
        return {
            "User-Agent": self.settings.sec_user_agent,
            "Accept-Encoding": "gzip, deflate",
            "Host": "www.sec.gov",
        }

    def _data_headers(self) -> dict[str, str]:
        return {
            "User-Agent": self.settings.sec_user_agent,
            "Accept-Encoding": "gzip, deflate",
            "Host": "data.sec.gov",
        }

    def _get_client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=60.0, follow_redirects=True)
        return self._client

    def resolve_cik(self, ticker: str) -> str | None:
        ticker = ticker.upper()
        if self._ticker_cik is None:
            client = self._get_client()
            resp = client.get(SEC_TICKERS, headers=self._headers())
            resp.raise_for_status()
            data = resp.json()
            self._ticker_cik = {
                v["ticker"].upper(): str(v["cik_str"]).zfill(10) for v in data.values()
            }
        return self._ticker_cik.get(ticker)

    def fetch_recent_filings(
        self,
        ticker: str,
        limit: int = 5,
        forms: set[str] | None = None,
    ) -> list[Document]:
        forms = forms or self.SUPPORTED
        cik = self.resolve_cik(ticker)
        if not cik:
            logger.warning("cik_not_found", ticker=ticker)
            return []

        client = self._get_client()
        url = SEC_SUBMISSIONS.format(cik=cik)
        resp = client.get(url, headers=self._data_headers())
        resp.raise_for_status()
        data = resp.json()

        recent = data.get("filings", {}).get("recent", {})
        forms_list: list[str] = recent.get("form", [])
        accessions: list[str] = recent.get("accessionNumber", [])
        primary_docs: list[str] = recent.get("primaryDocument", [])
        filing_dates: list[str] = recent.get("filingDate", [])
        descriptions: list[str] = recent.get("primaryDocDescription", [])

        docs: list[Document] = []
        for i, form in enumerate(forms_list):
            if form not in forms:
                continue
            if len(docs) >= limit:
                break

            accession = accessions[i]
            primary = primary_docs[i]
            filed = filing_dates[i]
            desc = descriptions[i] if i < len(descriptions) else form

            accession_nodash = accession.replace("-", "")
            cik_int = str(int(cik))
            filing_url = f"{SEC_ARCHIVES}/{cik_int}/{accession_nodash}/{primary}"

            text = self._fetch_filing_text(filing_url)
            if not text or len(text) < 200:
                logger.info("skip_short_filing", ticker=ticker, form=form, url=filing_url)
                continue

            # Cap very large filings, then split into sections for retrieval precision
            text = text[:150_000]
            from rag.sections import split_filing_into_sections

            section_docs = split_filing_into_sections(
                text,
                ticker=ticker.upper(),
                filing_type=FILING_MAP.get(form, FilingType.OTHER),
                title=f"{ticker.upper()} {form} — {desc} ({filed})",
                url=filing_url,
                filed_at=date.fromisoformat(filed),
                base_metadata={"accession": accession, "cik": cik, "form": form},
            )
            docs.extend(section_docs)
            for doc in section_docs:
                append_audit(
                    {
                        "agent": "edgar_ingestion",
                        "ticker": ticker,
                        "form": form,
                        "section": doc.section,
                        "doc_id": doc.id,
                        "content_hash": doc.content_hash,
                        "url": filing_url,
                    }
                )

        logger.info("edgar_ingest_complete", ticker=ticker, count=len(docs))
        return docs

    def _fetch_filing_text(self, url: str) -> str:
        client = self._get_client()
        # Archives host is www.sec.gov
        headers = {
            "User-Agent": self.settings.sec_user_agent,
            "Accept-Encoding": "gzip, deflate",
        }
        try:
            resp = client.get(url, headers=headers)
            resp.raise_for_status()
        except httpx.HTTPError as e:
            logger.error("filing_fetch_failed", url=url, error=str(e))
            return ""

        raw = resp.text
        # Strip HTML tags if present; keep readable text
        if "<html" in raw.lower() or "<DOCUMENT>" in raw:
            text = re.sub(r"(?is)<script.*?>.*?</script>", " ", raw)
            text = re.sub(r"(?is)<style.*?>.*?</style>", " ", text)
            text = re.sub(r"(?s)<[^>]+>", " ", text)
            text = re.sub(r"&nbsp;|&amp;|&lt;|&gt;|&quot;", " ", text)
            text = re.sub(r"\s+", " ", text).strip()
            return text
        return raw

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
