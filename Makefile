.PHONY: install test eval lint typecheck openapi up down reset dev-api dev-web ci

install:
	cd backend && uv sync --extra dev
	cd frontend && npm install

test:
	cd backend && uv run pytest

eval:
	cd backend && uv run python -m evals

lint:
	cd backend && uv run ruff check . && uv run ruff format --check .
	cd frontend && npm run lint

typecheck:
	cd backend && uv run mypy app evals
	cd frontend && npm run typecheck

openapi:
	cd backend && uv run python -m app.export_openapi ../frontend/openapi.json
	cd frontend && npm run generate:api

up:
	docker compose up --build

down:
	docker compose down

reset:
	docker compose down -v

dev-api:
	cd backend && uv run alembic upgrade head && uv run uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

dev-web:
	cd frontend && npm run dev

ci: lint typecheck test eval
	cd frontend && npm test
