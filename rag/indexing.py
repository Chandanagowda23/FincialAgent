"""Idempotent Chroma indexing keyed by content_hash."""

from __future__ import annotations

from pathlib import Path

import structlog
from langchain_chroma import Chroma
from langchain_core.documents import Document as LCDocument

from config.settings import get_settings
from config.utils import get_embeddings
from rag.chunking import chunk_document
from schemas.documents import Document

logger = structlog.get_logger()

COLLECTION = "finops_filings"


class VectorIndexer:
    def __init__(self, persist_dir: str | None = None):
        settings = get_settings()
        self.persist_dir = persist_dir or settings.chroma_persist_dir
        Path(self.persist_dir).mkdir(parents=True, exist_ok=True)
        self._store: Chroma | None = None

    @property
    def store(self) -> Chroma:
        if self._store is None:
            self._store = Chroma(
                collection_name=COLLECTION,
                embedding_function=get_embeddings(),
                persist_directory=self.persist_dir,
            )
        return self._store

    def _existing_hashes(self) -> set[str]:
        try:
            data = self.store.get(include=["metadatas"])
            metas = data.get("metadatas") or []
            return {m.get("content_hash", "") for m in metas if m}
        except Exception:  # noqa: BLE001
            return set()

    def index_documents(self, documents: list[Document]) -> int:
        """Index new documents only (skip if content_hash already present). Returns chunk count."""
        existing = self._existing_hashes()
        lc_docs: list[LCDocument] = []
        ids: list[str] = []

        for doc in documents:
            if doc.content_hash and doc.content_hash in existing:
                logger.info("skip_duplicate", ticker=doc.ticker, hash=doc.content_hash[:12])
                continue

            for chunk in chunk_document(doc):
                meta = {
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "ticker": chunk.ticker,
                    "source": chunk.source.value,
                    "filing_type": chunk.filing_type.value if chunk.filing_type else "",
                    "section": chunk.section or "",
                    "url": chunk.url or "",
                    "filed_at": chunk.filed_at.isoformat() if chunk.filed_at else "",
                    "content_hash": doc.content_hash,
                    "chunk_index": chunk.chunk_index,
                }
                lc_docs.append(LCDocument(page_content=chunk.text, metadata=meta))
                ids.append(chunk.chunk_id)

            if doc.content_hash:
                existing.add(doc.content_hash)

        if not lc_docs:
            logger.info("nothing_to_index")
            return 0

        self.store.add_documents(lc_docs, ids=ids)
        logger.info("indexed_chunks", count=len(lc_docs))
        return len(lc_docs)
