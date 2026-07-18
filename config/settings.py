"""Central configuration via pydantic-settings."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import field_validator


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: str = ""
    anthropic_api_key: str = ""

    fast_model: str = "gpt-4o-mini"
    strong_model: str = "gpt-4o"
    embedding_model: str = "text-embedding-3-small"

    watchlist: str = "AAPL,MSFT,NVDA"

    chroma_persist_dir: str = "./data/chroma"
    memo_dir: str = "./data/memos"
    audit_log_path: str = "./data/audit/events.jsonl"
    review_queue_path: str = "./data/audit/human_review.jsonl"
    review_log_path: str = "./data/audit/review_decisions.jsonl"

    alert_confidence_threshold: float = 0.75
    human_review_threshold: float = 0.50

    slack_webhook_url: str = ""
    alert_email_to: str = ""
    log_level: str = "INFO"

    langsmith_tracing: bool = False
    langsmith_api_key: str = ""
    langsmith_project: str = "finops-sentinel"

    sec_user_agent: str = "FinOpsSentinel/0.1 (contact@example.com)"
    track_cost_baseline: bool = True
    fmp_api_key: str = ""

    # Approx USD per 1M tokens (OpenAI list prices as of late 2025 — update as needed)
    fast_input_cost_per_m: float = 0.15
    fast_output_cost_per_m: float = 0.60
    strong_input_cost_per_m: float = 2.50
    strong_output_cost_per_m: float = 10.00

    @field_validator("alert_confidence_threshold", "human_review_threshold", mode="before")
    def _normalize_thresholds(cls, value: float | str) -> float:
        if isinstance(value, str):
            value = float(value)
        if value < 0.0 or value > 1.0:
            raise ValueError("Thresholds must be between 0 and 1")
        return value

    @property
    def tickers(self) -> list[str]:
        return [t.strip().upper() for t in self.watchlist.split(",") if t.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
