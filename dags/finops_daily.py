"""
Airflow DAG stub — daily watchlist digest.

Deploy this file into an Airflow DAGs folder, or use the GitHub Actions
`scheduled-digest` job in .github/workflows/ci.yml for a lighter footprint.
"""

from __future__ import annotations

from datetime import datetime, timedelta

try:
    from airflow import DAG
    from airflow.operators.bash import BashOperator
except ImportError:  # pragma: no cover
    DAG = None  # type: ignore

DEFAULT_ARGS = {
    "owner": "finops-sentinel",
    "depends_on_past": False,
    "email_on_failure": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=10),
}

if DAG is not None:
    with DAG(
        dag_id="finops_sentinel_daily",
        default_args=DEFAULT_ARGS,
        description="Daily FinOps Sentinel watchlist ingest + agent pipeline",
        schedule_interval="0 13 * * 1-5",  # 13:00 UTC weekdays
        start_date=datetime(2026, 1, 1),
        catchup=False,
        tags=["finops", "agents"],
    ) as dag:
        ingest = BashOperator(
            task_id="ingest_watchlist",
            bash_command="cd /opt/finops-sentinel && python scripts/ingest_watchlist.py --filing-limit 3",
        )
        run = BashOperator(
            task_id="run_pipeline",
            bash_command="cd /opt/finops-sentinel && python scripts/run_pipeline.py --filing-limit 2",
        )
        ingest >> run
