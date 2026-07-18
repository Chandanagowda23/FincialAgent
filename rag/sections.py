"""Section-aware splitting for SEC filings (Item 1A, MD&A, etc.)."""

from __future__ import annotations

import re

from config.utils import content_hash
from schemas.documents import Document, DocumentSource, FilingType

# Common 10-K / 10-Q section markers (order matters — first match wins as start)
SECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("item_1a_risk_factors", re.compile(r"(?i)\bitem\s*1a[\.\s]+risk\s+factors\b")),
    ("item_1_business", re.compile(r"(?i)\bitem\s*1[\.\s]+business\b")),
    ("item_2_mda", re.compile(r"(?i)\bitem\s*2[\.\s]+management.?s?\s+discussion\b")),
    (
        "item_7_mda",
        re.compile(r"(?i)\bitem\s*7[\.\s]+management.?s?\s+discussion\b"),
    ),
    ("item_8_financials", re.compile(r"(?i)\bitem\s*8[\.\s]+financial\s+statements\b")),
    ("item_1_financials", re.compile(r"(?i)\bitem\s*1[\.\s]+financial\s+statements\b")),
    ("item_3_legal", re.compile(r"(?i)\bitem\s*3[\.\s]+legal\s+proceedings\b")),
    ("signatures", re.compile(r"(?i)\bsignatures\b")),
]


def split_filing_into_sections(
    text: str,
    *,
    ticker: str,
    filing_type: FilingType | None,
    title: str,
    url: str | None,
    filed_at,
    base_metadata: dict | None = None,
) -> list[Document]:
    """
    Split a full filing into section Documents for better retrieval precision.
    Falls back to a single 'full' document when markers are missing.
    """
    base_metadata = base_metadata or {}
    hits: list[tuple[int, str]] = []
    for name, pat in SECTION_PATTERNS:
        m = pat.search(text)
        if m:
            hits.append((m.start(), name))

    hits.sort(key=lambda x: x[0])
    # Dedupe overlapping starts (keep first name at each position)
    deduped: list[tuple[int, str]] = []
    seen_pos: set[int] = set()
    for pos, name in hits:
        if pos in seen_pos:
            continue
        seen_pos.add(pos)
        deduped.append((pos, name))

    if len(deduped) < 2:
        h = content_hash(text)
        return [
            Document(
                ticker=ticker,
                source=DocumentSource.EDGAR,
                title=title,
                content=text,
                url=url,
                filing_type=filing_type,
                section="full",
                filed_at=filed_at,
                content_hash=h,
                metadata={**base_metadata, "section": "full"},
            )
        ]

    docs: list[Document] = []
    for i, (start, name) in enumerate(deduped):
        end = deduped[i + 1][0] if i + 1 < len(deduped) else len(text)
        piece = text[start:end].strip()
        if len(piece) < 300:
            continue
        # Cap per-section to control embedding cost
        piece = piece[:40_000]
        h = content_hash(f"{ticker}:{name}:{piece[:2000]}")
        docs.append(
            Document(
                ticker=ticker,
                source=DocumentSource.EDGAR,
                title=f"{title} [{name}]",
                content=piece,
                url=url,
                filing_type=filing_type,
                section=name,
                filed_at=filed_at,
                content_hash=h,
                metadata={**base_metadata, "section": name},
            )
        )

    return docs or [
        Document(
            ticker=ticker,
            source=DocumentSource.EDGAR,
            title=title,
            content=text[:120_000],
            url=url,
            filing_type=filing_type,
            section="full",
            filed_at=filed_at,
            content_hash=content_hash(text[:120_000]),
            metadata={**base_metadata, "section": "full"},
        )
    ]
