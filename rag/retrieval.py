"""Grounded retrieval — every hit carries chunk_id for citation enforcement."""

from __future__ import annotations

import structlog
from langchain_chroma import Chroma

from config.settings import get_settings
from config.utils import get_embeddings
from rag.indexing import COLLECTION
from schemas.state import Citation

logger = structlog.get_logger()


class Retriever:
    def __init__(self, persist_dir: str | None = None, k: int = 6):
        settings = get_settings()
        self.k = k
        self.store = Chroma(
            collection_name=COLLECTION,
            embedding_function=get_embeddings(),
            persist_directory=persist_dir or settings.chroma_persist_dir,
        )

    def retrieve(
        self,
        query: str,
        ticker: str | None = None,
        k: int | None = None,
    ) -> list[Citation]:
        filt = {"ticker": ticker.upper()} if ticker else None
        try:
            results = self.store.similarity_search_with_score(
                query, k=k or self.k, filter=filt
            )
        except Exception as e:  # noqa: BLE001
            # Chroma filter can fail on empty collection
            logger.warning("retrieval_failed", error=str(e))
            return []

        citations: list[Citation] = []
        for doc, score in results:
            meta = doc.metadata or {}
            citations.append(
                Citation(
                    chunk_id=meta.get("chunk_id", ""),
                    doc_id=meta.get("doc_id", ""),
                    ticker=meta.get("ticker", ticker or ""),
                    excerpt=doc.page_content[:800],
                    url=meta.get("url") or None,
                    filing_type=meta.get("filing_type") or None,
                    section=meta.get("section") or None,
                    score=float(score) if score is not None else None,
                )
            )
        return citations

    def format_context(self, citations: list[Citation]) -> str:
        blocks = []
        for c in citations:
            blocks.append(
                f"[chunk_id={c.chunk_id} | {c.ticker} | {c.filing_type or c.section or 'n/a'}]\n"
                f"{c.excerpt}\n"
                f"URL: {c.url or 'n/a'}"
            )
        return "\n\n---\n\n".join(blocks)
