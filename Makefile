.PHONY: install test lint run-api run-ui ingest pipeline eval docker

install:
	pip install -e ".[dev]"

lint:
	ruff check .

test:
	pytest tests evals/run_eval.py -q -m "not eval"

eval:
	pytest evals/run_eval.py -q -m eval --tb=short

ingest:
	python scripts/ingest_watchlist.py --filing-limit 2

pipeline:
	python scripts/run_pipeline.py --ticker AAPL --filing-limit 1

run-api:
	uvicorn api.main:app --reload --port 8000

run-ui:
	streamlit run frontend/app.py --server.port 8501

docker:
	docker compose up --build --remove-orphans

docker-down:
	docker compose down
