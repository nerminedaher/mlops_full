"""
ZenML Monitoring Pipeline — 4 Steps
======================================
1. collect_inference_data    : gather reference + current feature distributions
2. run_evidently_report      : compute dataset drift, generate HTML reports
3. trigger_decision          : decide retrain based on drift threshold
4. store_monitoring_artifacts: log everything to MLflow
"""

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Dict, Tuple

import mlflow
import numpy as np
import pandas as pd
import torch
from evidently.metric_preset import (
    ClassificationPreset,
    DataDriftPreset,
    DataQualityPreset,
)
from evidently.metrics import DatasetDriftMetric
from evidently.report import Report
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from zenml import step

from src.models.cnn import build_model
from src.utils.helpers import (
    CIFAR10_CLASSES,
    ensure_dirs,
    get_device,
    load_config,
)

logger = logging.getLogger(__name__)

CONFIG_PATH = os.getenv("CONFIG_PATH", "/app/configs/config.yaml")

_MEAN = (0.4914, 0.4822, 0.4465)
_STD  = (0.2470, 0.2435, 0.2616)
EVAL_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(_MEAN, _STD),
])


def _load_model(cfg: dict, device: torch.device) -> torch.nn.Module:
    """Load best trained model, or random weights if no checkpoint exists."""
    model = build_model(cfg).to(device)
    ckpt_path = Path("/app/models/best_model.pth")
    if ckpt_path.exists():
        ckpt = torch.load(str(ckpt_path), map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        logger.info("Loaded trained model checkpoint.")
    else:
        logger.warning("No checkpoint found — using untrained model weights.")
    model.eval()
    return model


def _extract_probs(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, list, list]:
    """Run inference; return (probs, predictions, labels)."""
    all_probs, all_preds, all_labels = [], [], []
    with torch.no_grad():
        for imgs, lbls in loader:
            p = torch.softmax(model(imgs.to(device)), dim=1).cpu().numpy()
            all_probs.extend(p)
            all_preds.extend(p.argmax(axis=1).tolist())
            all_labels.extend(lbls.tolist())
    return np.array(all_probs), all_preds, all_labels


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — collect_inference_data
# ─────────────────────────────────────────────────────────────────────────────
@step(name="collect_inference_data")
def collect_inference_data() -> Annotated[Dict[str, Any], "inference_data"]:
    """
    Simulate production inference logs.

    Reference window : first N test samples  → stable distribution
    Current window   : last M test samples   + injected Gaussian noise
                       to simulate covariate / concept drift.

    In production, replace with reads from a feature store / inference log DB.
    """
    cfg      = load_config(CONFIG_PATH)
    data_dir = cfg["data"]["data_dir"]
    ref_size = cfg["monitoring"]["reference_window"]
    cur_size = cfg["monitoring"]["current_window"]
    device   = get_device()

    test_ds = datasets.CIFAR10(root=data_dir, train=False, transform=EVAL_TRANSFORM, download=True)

    ref_indices = list(range(ref_size))
    cur_indices = list(range(len(test_ds) - cur_size, len(test_ds)))

    ref_loader = DataLoader(Subset(test_ds, ref_indices), batch_size=256, shuffle=False, num_workers=0)
    cur_loader = DataLoader(Subset(test_ds, cur_indices), batch_size=256, shuffle=False, num_workers=0)

    model = _load_model(cfg, device)

    ref_probs, ref_preds, ref_labels = _extract_probs(model, ref_loader, device)
    cur_probs, cur_preds, cur_labels = _extract_probs(model, cur_loader, device)

    # ── Inject synthetic drift for demonstration ──────────────────────────────
    rng         = np.random.default_rng(seed=42)
    noise_scale = 0.12   # increase to force drift trigger
    cur_probs  += rng.normal(0, noise_scale, cur_probs.shape)
    cur_probs   = np.clip(cur_probs, 0.0, 1.0)
    cur_probs  /= cur_probs.sum(axis=1, keepdims=True)  # re-normalise
    cur_preds   = cur_probs.argmax(axis=1).tolist()

    logger.info(
        f"✅ collect_inference_data — "
        f"reference={ref_size}, current={cur_size}, drift_noise={noise_scale}"
    )

    return {
        "reference_probs":  ref_probs.tolist(),
        "current_probs":    cur_probs.tolist(),
        "reference_labels": ref_labels,
        "current_labels":   cur_labels,
        "reference_preds":  ref_preds,
        "current_preds":    cur_preds,
        "class_names":      CIFAR10_CLASSES,
        "timestamp":        datetime.utcnow().isoformat(),
        "ref_size":         ref_size,
        "cur_size":         cur_size,
    }


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — run_evidently_report
# ─────────────────────────────────────────────────────────────────────────────
@step(name="run_evidently_report")
def run_evidently_report(
    inference_data: Dict[str, Any],
) -> Annotated[Dict[str, Any], "drift_results"]:
    """
    Run Evidently reports:
      • DatasetDrift + DataDrift + DataQuality  → drift_report_<ts>.html
      • ClassificationPreset                    → classification_report_<ts>.html
    """
    cfg         = load_config(CONFIG_PATH)
    class_names = inference_data["class_names"]
    ref_probs   = np.array(inference_data["reference_probs"])
    cur_probs   = np.array(inference_data["current_probs"])

    # ── Build DataFrames ──────────────────────────────────────────────────────
    prob_cols = [f"prob_{c}" for c in class_names]

    ref_df = pd.DataFrame(ref_probs, columns=prob_cols)
    cur_df = pd.DataFrame(cur_probs, columns=prob_cols)

    ref_df["target"]     = inference_data["reference_labels"]
    cur_df["target"]     = inference_data["current_labels"]
    ref_df["prediction"] = inference_data["reference_preds"]
    cur_df["prediction"] = inference_data["current_preds"]

    # ── Drift + quality report ────────────────────────────────────────────────
    drift_report = Report(metrics=[
        DatasetDriftMetric(),
        DataDriftPreset(),
        DataQualityPreset(),
    ])
    drift_report.run(reference_data=ref_df, current_data=cur_df)

    # ── Classification performance report ─────────────────────────────────────
    clf_report = Report(metrics=[ClassificationPreset()])
    clf_report.run(reference_data=ref_df, current_data=cur_df)

    # ── Save HTML ─────────────────────────────────────────────────────────────
    reports_dir = Path(cfg["monitoring"]["reports_dir"])
    ensure_dirs(str(reports_dir))
    ts        = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    drift_html = str(reports_dir / f"drift_report_{ts}.html")
    clf_html   = str(reports_dir / f"classification_report_{ts}.html")
    drift_report.save_html(drift_html)
    clf_report.save_html(clf_html)

    # ── Extract summary scalars ───────────────────────────────────────────────
    result_dict    = drift_report.as_dict()
    ds_drift_res   = result_dict["metrics"][0]["result"]
    drift_detected = bool(ds_drift_res.get("dataset_drift", False))
    drift_share    = float(ds_drift_res.get("share_of_drifted_columns", 0.0))
    num_drifted    = int(ds_drift_res.get("number_of_drifted_columns", 0))

    logger.info(
        f"✅ run_evidently_report — drift_detected={drift_detected}, "
        f"share={drift_share:.3f}, drifted_cols={num_drifted}"
    )
    logger.info(f"  Drift report → {drift_html}")
    logger.info(f"  Clf report   → {clf_html}")

    return {
        "drift_detected":             drift_detected,
        "drift_share":                drift_share,
        "num_drifted_columns":        num_drifted,
        "drift_report_path":          drift_html,
        "classification_report_path": clf_html,
        "threshold":                  cfg["monitoring"]["drift_threshold"],
        "timestamp":                  inference_data["timestamp"],
    }


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — trigger_decision
# ─────────────────────────────────────────────────────────────────────────────
@step(name="trigger_decision")
def trigger_decision(
    drift_results: Dict[str, Any],
) -> Annotated[Dict[str, Any], "trigger_output"]:
    """
    Evaluate drift results against the configured threshold.
    Write a retrain_flag.json if retraining is needed.
    """
    cfg             = load_config(CONFIG_PATH)
    threshold       = cfg["monitoring"]["drift_threshold"]
    retrain_enabled = cfg["monitoring"]["retrain_on_drift"]
    drift_detected  = drift_results["drift_detected"]
    drift_share     = drift_results["drift_share"]

    should_retrain = retrain_enabled and (
        drift_detected or drift_share > threshold
    )

    decision = {
        "should_retrain": should_retrain,
        "reason": (
            f"Drift detected — share={drift_share:.3f} exceeds threshold={threshold}"
            if should_retrain
            else f"No significant drift — share={drift_share:.3f} ≤ threshold={threshold}"
        ),
        "drift_share":    drift_share,
        "drift_detected": drift_detected,
        "threshold":      threshold,
        "timestamp":      drift_results["timestamp"],
    }

    if should_retrain:
        logger.warning(f"⚠️  RETRAIN TRIGGERED: {decision['reason']}")
        flag_path = Path(cfg["monitoring"]["reports_dir"]) / "retrain_flag.json"
        flag_path.parent.mkdir(parents=True, exist_ok=True)
        with open(flag_path, "w") as f:
            json.dump(decision, f, indent=2)
        logger.info(f"  Retrain flag → {flag_path}")
    else:
        logger.info(f"✅ trigger_decision — no retrain: {decision['reason']}")

    return decision


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — store_monitoring_artifacts
# ─────────────────────────────────────────────────────────────────────────────
@step(name="store_monitoring_artifacts")
def store_monitoring_artifacts(
    drift_results: Dict[str, Any],
    trigger_output: Dict[str, Any],
) -> Annotated[str, "artifact_summary"]:
    """
    Log all monitoring metrics and HTML reports to the local MLflow
    experiment 'cifar10-monitoring'.
    """
    cfg = load_config(CONFIG_PATH)
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["monitoring_experiment"])

    with mlflow.start_run(run_name=f"monitoring-{drift_results['timestamp']}"):
        # Scalar metrics
        mlflow.log_metrics({
            "drift_share":         drift_results["drift_share"],
            "num_drifted_columns": float(drift_results["num_drifted_columns"]),
            "drift_detected":      float(drift_results["drift_detected"]),
            "should_retrain":      float(trigger_output["should_retrain"]),
        })
        mlflow.log_params({
            "threshold": drift_results["threshold"],
            "timestamp": drift_results["timestamp"],
        })

        # HTML reports
        mlflow.log_artifact(
            drift_results["drift_report_path"],
            artifact_path="evidently/drift",
        )
        mlflow.log_artifact(
            drift_results["classification_report_path"],
            artifact_path="evidently/classification",
        )

        # Decision JSON
        reports_dir  = Path(cfg["monitoring"]["reports_dir"])
        decision_path = str(reports_dir / "trigger_decision.json")
        with open(decision_path, "w") as f:
            json.dump(trigger_output, f, indent=2)
        mlflow.log_artifact(decision_path, artifact_path="evidently/decision")

        mlflow.set_tag("retrain_triggered", str(trigger_output["should_retrain"]))

    summary = (
        f"monitoring complete | "
        f"drift_share={drift_results['drift_share']:.3f} | "
        f"retrain={trigger_output['should_retrain']}"
    )
    logger.info(f"✅ store_monitoring_artifacts — {summary}")
    return summary
