"""Streamlit dashboard — digest of what changed and why, with sources."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import streamlit as st

from config.settings import get_settings

st.set_page_config(page_title="FinOps Sentinel", page_icon="📡", layout="wide")

API = st.sidebar.text_input("API base URL", value="http://127.0.0.1:8000")
settings = get_settings()

st.title("FinOps Sentinel")
st.caption("Autonomous financial research & alerting — grounded memos, not a chatbot.")

tab_run, tab_history, tab_audit, tab_review = st.tabs(
    ["Run digest", "Run history", "Audit trail", "Human review"]
)

with tab_run:
    try:
        wl = httpx.get(f"{API}/watchlist", timeout=5.0).json().get("tickers", settings.tickers)
    except httpx.HTTPError:
        wl = settings.tickers

    ticker = st.selectbox("Ticker", options=list(dict.fromkeys(wl + ["AAPL", "MSFT", "NVDA", "Custom"])))
    if ticker == "Custom":
        ticker = st.text_input("Custom ticker", value="AAPL").upper()
    query = st.text_input(
        "Optional research question",
        placeholder="What changed in the latest 10-Q vs prior quarter?",
    )
    filing_limit = st.slider("Filings to ingest", 1, 5, 1)

    if st.button("Run pipeline", type="primary"):
        with st.spinner(f"Running FinOps Sentinel for {ticker}..."):
            try:
                payload = {
                    "ticker": ticker,
                    "event_type": "scheduled_digest",
                    "filing_limit": filing_limit,
                }
                if query:
                    payload["query"] = query
                resp = httpx.post(f"{API}/run", json=payload, timeout=600.0)
                if resp.status_code != 200:
                    st.error(resp.text)
                else:
                    st.session_state["last_run"] = resp.json()
            except httpx.HTTPError as e:
                st.error(f"API unreachable: {e}")

    data = st.session_state.get("last_run")
    if data:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Action", data.get("action") or "—")
        c2.metric("Findings", data.get("findings_count", 0))
        c3.metric("Cost USD", f"{data.get('total_cost_usd', 0):.4f}")
        savings = data.get("cost_savings_pct")
        c4.metric("vs all-strong", f"{savings}%" if savings is not None else "—")

        st.subheader(data.get("memo_title") or "Memo")
        st.markdown(data.get("memo_markdown") or "_No memo produced._")
        st.caption(f"run_id: {data.get('run_id')}")

        with st.expander("Agent traces"):
            st.json(data.get("traces") or [])
        if data.get("errors"):
            st.warning(data["errors"])

with tab_history:
    if st.button("Refresh history"):
        try:
            st.session_state["runs"] = httpx.get(f"{API}/runs", timeout=30.0).json().get("runs", [])
        except httpx.HTTPError as e:
            st.error(str(e))
    runs = st.session_state.get("runs")
    if runs is None:
        try:
            runs = httpx.get(f"{API}/runs", timeout=10.0).json().get("runs", [])
            st.session_state["runs"] = runs
        except httpx.HTTPError:
            runs = []
    if runs:
        st.dataframe(runs, use_container_width=True)
        selected = st.selectbox("Open run", options=[r["run_id"] for r in runs])
        if selected and st.button("Load memo"):
            detail = httpx.get(f"{API}/runs/{selected}", timeout=30.0).json()
            st.subheader(detail.get("memo_title") or selected)
            st.markdown(detail.get("memo_markdown") or "_empty_")
            with st.expander("Findings / traces"):
                st.json({"findings": detail.get("findings"), "traces": detail.get("traces")})
    else:
        st.info("No saved runs yet. Run a digest first.")

with tab_audit:
    if st.button("Refresh audit"):
        try:
            st.session_state["audit"] = httpx.get(f"{API}/audit/recent", timeout=30.0).json().get(
                "events", []
            )
        except httpx.HTTPError as e:
            st.error(str(e))
    path = Path(settings.audit_log_path)
    events = st.session_state.get("audit")
    if events is None and path.exists():
        lines = path.read_text(encoding="utf-8").strip().splitlines()[-50:]
        events = list(reversed([json.loads(x) for x in lines]))
    if events:
        st.dataframe(events, use_container_width=True)
    else:
        st.info("No audit events yet.")

with tab_review:
    try:
        items = httpx.get(f"{API}/review/queue", timeout=10.0).json().get("items", [])
    except httpx.HTTPError:
        path = Path("./data/audit/human_review.jsonl")
        items = (
            [json.loads(x) for x in path.read_text().strip().splitlines()[-50:]]
            if path.exists()
            else []
        )
        items = list(reversed(items))

    if not items:
        st.info("Human review queue is empty.")
    else:
        st.dataframe(items, use_container_width=True)
        run_id = st.selectbox("Resolve run", options=[i.get("run_id") for i in items if i.get("run_id")])
        decision = st.selectbox("Decision", ["dismiss", "approve_alert", "escalate"])
        notes = st.text_input("Notes")
        if st.button("Submit review decision") and run_id:
            try:
                resp = httpx.post(
                    f"{API}/review/resolve",
                    json={"run_id": run_id, "decision": decision, "notes": notes},
                    timeout=30.0,
                )
                st.success(resp.json())
            except httpx.HTTPError as e:
                st.error(str(e))
