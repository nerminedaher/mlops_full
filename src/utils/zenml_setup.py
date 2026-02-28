"""
ZenML Stack Setup
==================
Connects to the ZenML server and registers the MLflow experiment tracker.
Called once before running any pipeline.
"""

import logging
import os
import subprocess
import time

import requests

logger = logging.getLogger(__name__)


def wait_for_service(url: str, name: str, retries: int = 40, delay: int = 5) -> None:
    """Poll a health endpoint until it responds 200 or retries are exhausted."""
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, timeout=4)
            if resp.status_code == 200:
                logger.info(f"✅ {name} is ready")
                return
        except Exception:
            pass
        logger.info(f"⏳ Waiting for {name} ({attempt}/{retries}) …")
        time.sleep(delay)
    raise RuntimeError(f"{name} did not become ready at {url}")


def _run(cmd: list, ignore_errors: bool = False) -> subprocess.CompletedProcess:
    logger.debug(f"$ {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 and not ignore_errors:
        logger.warning(f"Command failed: {result.stderr[:300]}")
    return result


def configure_zenml_stack() -> None:
    """
    1. Wait for ZenML & MLflow to be reachable
    2. Connect the ZenML CLI to the ZenML server
    3. Register MLflow experiment tracker (if not already present)
    4. Register and activate the MLOps stack
    """
    zenml_url   = os.environ.get("ZENML_STORE_URL",       "http://zenml:8080")
    mlflow_uri  = os.environ.get("MLFLOW_TRACKING_URI",   "http://mlflow:5000")
    mlflow_s3   = os.environ.get("MLFLOW_S3_ENDPOINT_URL","http://minio:9000")
    aws_key     = os.environ.get("AWS_ACCESS_KEY_ID",      "minioadmin")
    aws_secret  = os.environ.get("AWS_SECRET_ACCESS_KEY",  "minioadmin123")

    # ── Wait for services ────────────────────────────────────────────────────
    wait_for_service(f"{zenml_url}/health",  "ZenML")
    wait_for_service(f"{mlflow_uri}/health", "MLflow")

    # ── Connect CLI → ZenML server ───────────────────────────────────────────
    _run([
        "zenml", "connect",
        "--url",       zenml_url,
        "--username",  "admin",
        "--password",  "admin",
        "--no-verify-ssl",
    ], ignore_errors=True)

    # ── Register MLflow experiment tracker ───────────────────────────────────
    _run([
        "zenml", "experiment-tracker", "register", "mlflow-tracker",
        "--flavor=mlflow",
        f"--tracking_uri={mlflow_uri}",
        f"--tracking_username=admin",
        f"--tracking_password=",
    ], ignore_errors=True)

    # ── Register S3/MinIO artifact store ─────────────────────────────────────
    _run([
        "zenml", "artifact-store", "register", "minio-store",
        "--flavor=s3",
        "--path=s3://dvc-bucket/zenml-artifacts",
        f"--client_kwargs={{\"endpoint_url\": \"{mlflow_s3}\", "
        f"\"aws_access_key_id\": \"{aws_key}\", "
        f"\"aws_secret_access_key\": \"{aws_secret}\"}}",
    ], ignore_errors=True)

    # ── Register + activate stack ─────────────────────────────────────────────
    _run([
        "zenml", "stack", "register", "mlops-stack",
        "-e", "mlflow-tracker",
        "-a", "minio-store",
    ], ignore_errors=True)

    _run([
        "zenml", "stack", "set", "mlops-stack",
    ], ignore_errors=True)

    logger.info("✅ ZenML stack configured: mlops-stack")
