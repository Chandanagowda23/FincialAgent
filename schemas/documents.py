"""Common document schema used by all ingestion agents before indexing."""

from datetime import date, datetime
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


class DocumentSource(str, Enum):
    EDGAR = "edgar"
    TRANSCRIPT = "transcript"
    MARKET_DATA = "market_data"
    NEWS = "news"


class FilingType(str, Enum):
    TEN_K = "10-K"
    TEN_Q = "10-Q"
    EIGHT_K = "8-K"
    OTHER = "OTHER"


class Document(BaseModel):
    """Normalized unit ingested into the vector store."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    ticker: str
    source: DocumentSource
    title: str
    content: str
    url: str | None = None
    filing_type: FilingType | None = None
    section: str | None = None
    filed_at: date | None = None
    ingested_at: datetime = Field(default_factory=datetime.utcnow)
    content_hash: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)

    def index_metadata(self) -> dict[str, Any]:
        """Flattened metadata safe for Chroma (primitives only)."""
        return {
            "doc_id": self.id,
            "ticker": self.ticker,
            "source": self.source.value,
            "title": self.title[:200],
            "url": self.url or "",
            "filing_type": self.filing_type.value if self.filing_type else "",
            "section": self.section or "",
            "filed_at": self.filed_at.isoformat() if self.filed_at else "",
            "content_hash": self.content_hash,
            **{k: str(v) for k, v in self.metadata.items()},
        }


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    ticker: str
    text: str
    chunk_index: int
    source: DocumentSource
    filing_type: FilingType | None = None
    section: str | None = None
    url: str | None = None
    filed_at: date | None = None
    start_char: int = 0
    end_char: int = 0
