.PHONY: install test lint format demo api ui eval-download eval up down

install:
	pip install -e ".[ui,dev]"

test:
	pytest

lint:
	ruff check .
	ruff format --check .

format:
	ruff format .
	ruff check . --fix

demo:
	finsight edgar AAPL MSFT NVDA --count 2

api:
	finsight serve --reload

ui:
	streamlit run ui/app.py

eval-download:
	finsight financebench download --limit 40 --doc-types 10k
	finsight financebench ingest

eval:
	finsight eval --dataset financebench

up:
	docker compose up --build

down:
	docker compose down
