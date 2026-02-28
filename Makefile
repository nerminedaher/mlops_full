.PHONY: help build up down train monitor logs clean ps

# ── Colour helpers ────────────────────────────────────────────────────────────
GREEN  := \033[0;32m
YELLOW := \033[1;33m
RESET  := \033[0m

help:
	@echo ""
	@echo "$(GREEN)CIFAR-10 MLOps — Available Commands$(RESET)"
	@echo "──────────────────────────────────────────────────────────────"
	@echo "  make build    Build all Docker images"
	@echo "  make up       Start infrastructure (MinIO, PostgreSQL, MLflow, ZenML)"
	@echo "  make down     Stop all containers"
	@echo "  make train    Run training pipeline"
	@echo "  make monitor  Run monitoring pipeline (+ auto-retrain on drift)"
	@echo "  make logs     Follow logs for all running services"
	@echo "  make ps       Show container status"
	@echo "  make clean    Remove containers, volumes, and generated files"
	@echo ""
	@echo "$(YELLOW)Service URLs (after 'make up'):$(RESET)"
	@echo "  MLflow UI  → http://localhost:5000"
	@echo "  MinIO      → http://localhost:9001  (minioadmin / minioadmin123)"
	@echo "  ZenML      → http://localhost:8080  (admin / admin)"
	@echo ""

build:
	docker compose build

up: build
	@echo "$(GREEN)Starting infrastructure services ...$(RESET)"
	docker compose up -d minio postgres
	@echo "Waiting for MinIO and PostgreSQL ..."
	@sleep 8
	docker compose up -d minio-init
	docker compose up -d mlflow zenml
	@echo "$(GREEN)Infrastructure started. Services may take ~30s to be fully healthy.$(RESET)"
	@echo "  MLflow UI  → http://localhost:5000"
	@echo "  MinIO UI   → http://localhost:9001"
	@echo "  ZenML UI   → http://localhost:8080"

ps:
	docker compose ps

down:
	docker compose down

train:
	@echo "$(GREEN)Running training pipeline ...$(RESET)"
	docker compose --profile training up trainer --abort-on-container-exit --no-recreate
	docker compose --profile training rm -f trainer

monitor:
	@echo "$(GREEN)Running monitoring pipeline ...$(RESET)"
	docker compose --profile monitoring up monitor --abort-on-container-exit --no-recreate
	docker compose --profile monitoring rm -f monitor

logs:
	docker compose logs -f --tail=100

logs-mlflow:
	docker compose logs -f mlflow

logs-zenml:
	docker compose logs -f zenml

clean:
	docker compose down -v --remove-orphans
	rm -rf reports/* models/best_model.pth models/export
	find . -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	@echo "$(GREEN)Clean complete.$(RESET)"
