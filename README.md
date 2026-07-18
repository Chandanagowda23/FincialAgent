# FinOps Sentinel

Autonomous multi-agent financial research & alerting copilot. Watches a public-company portfolio, ingests SEC filings / transcripts / market data on a schedule, detects material anomalies, and emits **cited memos + gated alerts** — not a chatbot demo.

## Problem

Equity monitoring still depends on humans noticing filings, skimming 10-Qs, and deciding whether something is material. FinOps Sentinel runs that loop autonomously: ingest → retrieve → quantify → reason → verify → act — with an eval harness and cost/latency traces so regressions are visible before they ship.

## Architecture

```mermaid
flowchart TD
    E[Watchlist Event] --> S[Supervisor]
    S --> I[Ingestion Agents]
    I --> V[(Chroma Vector Store)]
    S --> R[Research Agent RAG]
    V --> R
    S --> Q[Quant Agent pandas]
    R --> A[Anomaly Agent dual-LLM]
    Q --> A
    A --> Ver[Verifier Agent]
    Ver --> W[Report Writer]
    W --> Act[Action Agent]
    Act -->|conf >= 0.75| Slack[Slack / Email]
    Act -->|0.50–0.75| HR[Human Review Queue]
    Act -->|below 0.50| Discard[Discard]
    S -.-> T[Audit + Prometheus + LangSmith]
```

### Why these design decisions

| Decision | Rationale |
|---|---|
| **Supervisor + typed `GraphState` (Pydantic)** | Explicit routing and schema-validated handoffs beat opaque prompt chains. |
| **Quant Agent has no LLM** | Margins, z-scores, and QoQ deltas are deterministic. |
| **Dual-LLM orchestration** | Fast model for extraction; strong model for synthesis + verification. Cost vs all-strong baseline logged every run. |
| **Verifier before Action** | Cross-agent claim-to-source check + confidence gating. |
| **Section-aware EDGAR split** | Item 1A / MD&A chunks improve citation precision vs raw full-text. |
| **Chroma locally** | Zero-key local demo; swap store later without rewriting agents. |
| **GH Actions cron (+ Airflow stub)** | Daily loop with low ops burden; Airflow DAG included for production-shaped scheduling. |

## Hallucination mitigation (6 layers)

1. Retrieval grounding — claims carry `chunk_id`s  
2. Structured output validation — Pydantic + retry  
3. Citation enforcement — Report Writer strips uncited numeric lines  
4. Cross-agent verification — Verifier re-checks claims (strong model)  
5. Confidence gating — discard / human review / alert  
6. Eval regression — 34 labeled cases in CI  

## Quick start

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env   # set OPENAI_API_KEY + SEC_USER_AGENT

make ingest            # or: python scripts/ingest_watchlist.py
make pipeline          # AAPL end-to-end
make run-api           # http://127.0.0.1:8000/docs
make run-ui            # http://127.0.0.1:8501
```

Docker (API, Streamlit, Prometheus, Grafana):

```bash
docker compose up --build
```

Production notes:
- Configure secrets via environment variables instead of `.env` in hosted environments.
- Use `OPENAI_API_KEY`, `SEC_USER_AGENT`, `CHROMA_PERSIST_DIR`, `MEMO_DIR`, `AUDIT_LOG_PATH`, `REVIEW_QUEUE_PATH`, and `REVIEW_LOG_PATH`.
- For container deployments, mount `./data` as a persistent volume and avoid shipping local vector store assets by excluding `data/chroma` from source artifacts.

Deploy: `render.yaml` (Render free tier) or `fly.toml` (Fly.io).

## Published repository

The project is published to GitHub:

- https://github.com/Chandanagowda23/FinOpsSentinel

## Release note

- Updated production deployment and startup artifacts
- Added structured logging, container entrypoint, and Kubernetes manifest
- Improved config-driven audit/review persistence and deployment readiness

## Measured results (live AAPL run)

| Metric | Result |
|---|---|
| End-to-end status | Success — memo + `human_review` action |
| Chunks indexed | 123 (filing + market snapshot; sections thereafter) |
| Findings | 2 |
| Dual-LLM cost | **$0.019** / run |
| Savings vs all-strong baseline | **~28%** |
| Offline anomaly label P/R | **≥ 0.9** (7 labeled policy cases) |
| Eval set size | **34** cases |
| Latency | ~30s single-ticker (filing_limit=1) |

> Re-run `pytest -m eval` after ingest to refresh faithfulness/citation means for your key/models.

## Repo layout

```
agents/           # supervisor + specialists + ingestion
schemas/          # Document + GraphState
rag/              # chunk → section split → index → retrieve
store/            # persisted memos + review decisions
orchestration/    # LangGraph graph
evals/            # 34 labeled cases + harness
api/              # FastAPI (+ /metrics)
frontend/         # Streamlit digest / history / review
dags/             # Airflow stub
observability/    # Prometheus + Grafana
.github/workflows # lint, test, eval, docker, weekday cron
render.yaml       # Render blueprint
fly.toml          # Fly.io API
```

## Limitations & next at scale

- Transcript fixtures ship for AAPL/MSFT/NVDA; wire `FMP_API_KEY` for live calls.
- HTML EDGAR parsing is regex-based — production would use SEC XBRL / structured exhibits.
- Alert precision needs a labeled week of live alerts before claiming production-ready P/R.
- Chroma is fine for <50 tickers; move to Pinecone + hybrid BM25 for multi-tenant scale.
- Free-tier hosts sleep — cold starts will dominate demo latency.

## Resume bullet

> Built and deployed an autonomous multi-agent financial monitoring system (LangGraph, RAG, dual-LLM orchestration) with a 6-layer hallucination mitigation framework and CI-gated eval harness; dual-LLM routing cut inference cost ~28% vs all-strong baseline on live runs.

## License

MIT — public-market data only.
