"""Chunking with overlap — preserves ticker/filing metadata on every chunk."""

from __future__ import annotations

import hashlib

from schemas.documents import Chunk, Document


def chunk_document(
    doc: Document,
    chunk_size: int = 1200,
    overlap: int = 200,
) -> list[Chunk]:
    text = doc.content.strip()
    if not text:
        return []

    chunks: list[Chunk] = []
    start = 0
    idx = 0
    n = len(text)

    while start < n:
        end = min(start + chunk_size, n)
        # Prefer breaking on sentence/paragraph boundaries
        if end < n:
            window = text[start:end]
            for sep in ("\n\n", ". ", "; ", "\n"):
                pos = window.rfind(sep)
                if pos > chunk_size * 0.4:
                    end = start + pos + len(sep)
                    break

        piece = text[start:end].strip()
        if piece:
            raw_id = f"{doc.id}:{idx}:{piece[:40]}"
            chunk_id = hashlib.sha256(raw_id.encode()).hexdigest()[:16]
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_id=doc.id,
                    ticker=doc.ticker,
                    text=piece,
                    chunk_index=idx,
                    source=doc.source,
                    filing_type=doc.filing_type,
                    section=doc.section,
                    url=doc.url,
                    filed_at=doc.filed_at,
                    start_char=start,
                    end_char=end,
                )
            )
            idx += 1

        if end >= n:
            break
        start = max(end - overlap, start + 1)

    return chunks
