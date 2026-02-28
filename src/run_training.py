#!/usr/bin/env python3
"""
Training Pipeline Entry Point
================================
Called by the `trainer` Docker container.

Flow:
  1. Configure ZenML stack (connect to server, register MLflow tracker)
  2. Execute training_pipeline via ZenML
"""

import logging
import sys
from pathlib import Path

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("/app/reports/training.log", mode="a"),
    ],
)
logger = logging.getLogger(__name__)


def main() -> None:
    # Ensure reports dir exists (needed for logging above)
    Path("/app/reports").mkdir(parents=True, exist_ok=True)
    Path("/app/models").mkdir(parents=True, exist_ok=True)

    # ── 1. ZenML stack setup ─────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("  CONFIGURING ZENML STACK")
    logger.info("=" * 60)
    from src.utils.zenml_setup import configure_zenml_stack
    configure_zenml_stack()

    # ── 2. Run training pipeline ─────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("  STARTING TRAINING PIPELINE")
    logger.info("=" * 60)

    from src.pipelines.pipelines import training_pipeline
    training_pipeline()

    logger.info("=" * 60)
    logger.info("  ✅  TRAINING PIPELINE COMPLETE")
    logger.info("=" * 60)
    logger.info("  MLflow UI  → http://localhost:5000")
    logger.info("  ZenML  UI  → http://localhost:8080")


if __name__ == "__main__":
    main()
