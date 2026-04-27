.PHONY: install dev prod test lint clean docker-build docker-up docker-down

# ── Setup ─────────────────────────────────────────────────────────
install:
	python -m pip install --upgrade pip
	pip install -r requirements.txt

venv:
	python -m venv venv
	@echo "Activate with: source venv/bin/activate  (or venv\\Scripts\\activate on Windows)"

# ── Run ───────────────────────────────────────────────────────────
dev:
	uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

prod:
	uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 2

# ── Test ──────────────────────────────────────────────────────────
test:
	pytest tests/ -v --tb=short

test-chunker:
	pytest tests/test_chunker.py -v

test-embedder:
	pytest tests/test_embedder.py -v

test-api:
	pytest tests/test_api.py -v

# ── Docker ────────────────────────────────────────────────────────
docker-build:
	docker-compose build

docker-up:
	docker-compose up -d

docker-down:
	docker-compose down

docker-logs:
	docker-compose logs -f highwatch-rag

# ── Cleanup ───────────────────────────────────────────────────────
clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null; true
	find . -name "*.pyc" -delete 2>/dev/null; true
	rm -rf .pytest_cache dist build *.egg-info

clean-data:
	rm -rf data/documents/* data/index/* data/db/*
	@echo "Cleared all synced data and index"
