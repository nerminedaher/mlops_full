#!/usr/bin/env python3
"""
Monitoring Pipeline Entry Point
==================================
Called by the `monitor` Docker container.

Flow:
  1. Configure ZenML stack
  2. Run monitoring_pipeline (collect → evidently → trigger → store)
  3. If drift was detected → automatically re-run training_pipeline
"""

import json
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
        logging.FileHandler("/app/reports/monitoring.log", mode="a"),
    ],
)
logger = logging.getLogger(__name__)


def main() -> None:
    Path("/app/reports").mkdir(parents=True, exist_ok=True)
    Path("/app/models").mkdir(parents=True, exist_ok=True)

    # ── 1. ZenML stack setup ─────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("  CONFIGURING ZENML STACK")
    logger.info("=" * 60)
    from src.utils.zenml_setup import configure_zenml_stack
    configure_zenml_stack()

    # ── 2. Run monitoring pipeline ───────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("  STARTING MONITORING PIPELINE")
    logger.info("=" * 60)

    from src.pipelines.pipelines import monitoring_pipeline
    monitoring_pipeline()

    logger.info("=" * 60)
    logger.info("  ✅  MONITORING PIPELINE COMPLETE")
    logger.info("=" * 60)

    # ── 3. Check retrain flag ────────────────────────────────────────────────
    flag_path = Path("/app/reports/retrain_flag.json")
    if flag_path.exists():
        with open(flag_path) as f:
            flag = json.load(f)

        if flag.get("should_retrain", False):
            logger.warning("⚠️  DRIFT DETECTED — TRIGGERING RETRAINING")
            logger.warning(f"   Reason: {flag.get('reason', 'N/A')}")
            logger.warning(f"   drift_share = {flag.get('drift_share', 0):.4f}")
            logger.info("=" * 60)
            logger.info("  STARTING RETRAINING PIPELINE")
            logger.info("=" * 60)

            from src.pipelines.pipelines import training_pipeline
            training_pipeline()

            logger.info("=" * 60)
            logger.info("  ✅  RETRAINING COMPLETE")
            logger.info("=" * 60)

            # Clear the retrain flag so it doesn't trigger again
            flag_path.unlink(missing_ok=True)
        else:
            logger.info(f"✅ No retraining needed: {flag.get('reason', '')}")
    else:
        logger.info("✅ No retrain flag found — monitoring done.")

    logger.info("  MLflow UI  → http://localhost:5000")
    logger.info("  ZenML  UI  → http://localhost:8080")
    logger.info("  Reports    → /app/reports/")


if __name__ == "__main__":
    main()
