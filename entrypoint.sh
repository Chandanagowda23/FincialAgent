#!/usr/bin/env bash
set -euo pipefail

mkdir -p "${CHROMA_PERSIST_DIR:-./data/chroma}"
mkdir -p "${MEMO_DIR:-./data/memos}"
mkdir -p "$(dirname "${AUDIT_LOG_PATH:-./data/audit/events.jsonl}")"
mkdir -p "$(dirname "${REVIEW_QUEUE_PATH:-./data/audit/human_review.jsonl}")"
mkdir -p "$(dirname "${REVIEW_LOG_PATH:-./data/audit/review_decisions.jsonl}")"

exec "$@"
