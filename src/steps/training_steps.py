"""
ZenML Training Pipeline — 8 Steps
===================================
1. ingest_data       : pull dataset via DVC / torchvision download
2. validate_data     : integrity checks on CIFAR-10
3. split_data        : stratified train / val / test split
4. preprocess        : define transforms, validate tensor shapes
5. train_model       : CNN training with MLflow tracking
6. evaluate_model    : full test-set evaluation + artifacts
7. register_model    : MLflow Model Registry
8. export_model      : TorchScript (.pt) + ONNX for serving
"""

import json
import logging
import os
import subprocess
from pathlib import Path
from typing import Annotated, Dict, List, Tuple, Any

import mlflow
import mlflow.pytorch
import numpy as np
import torch
import torch.nn as nn
from mlflow.models import infer_signature
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from tqdm import tqdm
from zenml import step

from src.models.cnn import CIFAR10CNN, build_model
from src.utils.helpers import (
    CIFAR10_CLASSES,
    ensure_dirs,
    get_device,
    load_config,
    set_seed,
)

logger = logging.getLogger(__name__)

CONFIG_PATH = os.getenv("CONFIG_PATH", "/app/configs/config.yaml")

# ── Canonical CIFAR-10 normalisation statistics ────────────────────────────
_MEAN = (0.4914, 0.4822, 0.4465)
_STD  = (0.2470, 0.2435, 0.2616)

TRAIN_TRANSFORM = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(_MEAN, _STD),
])

EVAL_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(_MEAN, _STD),
])


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — ingest_data
# ─────────────────────────────────────────────────────────────────────────────
@step(name="ingest_data")
def ingest_data() -> Annotated[str, "data_dir"]:
    """
    Download CIFAR-10 via torchvision (fallback) or pull from DVC remote.
    Returns the local data directory path.
    """
    cfg      = load_config(CONFIG_PATH)
    data_dir = cfg["data"]["data_dir"]
    ensure_dirs(data_dir)

    # Try DVC pull first (data already versioned)
    dvc_config = Path("/app/.dvc/config")
    if dvc_config.exists():
        logger.info("DVC config found — attempting dvc pull …")
        result = subprocess.run(
            ["dvc", "pull", "--no-run-cache", "-v"],
            capture_output=True, text=True, cwd="/app",
        )
        if result.returncode == 0:
            logger.info("✅ DVC pull succeeded")
        else:
            logger.warning(f"DVC pull failed (will use torchvision download): {result.stderr[:200]}")

    # Torchvision download (idempotent — skips if already present)
    logger.info(f"Downloading / verifying CIFAR-10 in '{data_dir}' …")
    datasets.CIFAR10(root=data_dir, train=True,  download=True)
    datasets.CIFAR10(root=data_dir, train=False, download=True)

    logger.info("✅ ingest_data complete")
    return data_dir


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — validate_data
# ─────────────────────────────────────────────────────────────────────────────
@step(name="validate_data")
def validate_data(data_dir: str) -> Annotated[bool, "data_valid"]:
    """Verify CIFAR-10 sample counts and class names."""
    train_ds = datasets.CIFAR10(root=data_dir, train=True,  download=False)
    test_ds  = datasets.CIFAR10(root=data_dir, train=False, download=False)

    assert len(train_ds) == 50_000, f"Expected 50 000 train samples, got {len(train_ds)}"
    assert len(test_ds)  == 10_000, f"Expected 10 000 test  samples, got {len(test_ds)}"
    assert list(train_ds.classes) == CIFAR10_CLASSES, "Class name mismatch!"

    # Spot-check: load one sample without error
    img, label = train_ds[0]
    assert isinstance(img, torch.Tensor) or hasattr(img, "size"), "Bad sample type"
    assert 0 <= label < 10, f"Label out of range: {label}"

    logger.info(f"✅ validate_data — train={len(train_ds)}, test={len(test_ds)}")
    return True


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — split_data
# ─────────────────────────────────────────────────────────────────────────────
@step(name="split_data")
def split_data(
    data_dir: str,
    data_valid: bool,
) -> Annotated[Dict[str, List[int]], "split_indices"]:
    """Stratified train / val / test index split."""
    cfg = load_config(CONFIG_PATH)
    set_seed(cfg["project"]["seed"])

    full = datasets.CIFAR10(root=data_dir, train=True, download=False)
    all_idx = list(range(len(full)))
    labels  = [full[i][1] for i in all_idx]

    # val ratio relative to (train + val) pool
    val_ratio = cfg["data"]["val_split"] / (
        cfg["data"]["train_split"] + cfg["data"]["val_split"]
    )

    train_idx, val_idx = train_test_split(
        all_idx, test_size=val_ratio, stratify=labels,
        random_state=cfg["project"]["seed"],
    )
    test_idx = list(range(10_000))

    logger.info(
        f"✅ split_data — train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}"
    )
    return {"train": train_idx, "val": val_idx, "test": test_idx}


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — preprocess
# ─────────────────────────────────────────────────────────────────────────────
@step(name="preprocess")
def preprocess(
    data_dir: str,
    split_indices: Dict[str, List[int]],
) -> Annotated[Dict[str, Any], "preprocess_meta"]:
    """
    Validate tensor shapes after applying transforms.
    Returns metadata dict (transforms are recreated at train time).
    """
    ds  = datasets.CIFAR10(root=data_dir, train=True, transform=TRAIN_TRANSFORM, download=False)
    img, _ = ds[0]
    assert img.shape == (3, 32, 32), f"Unexpected shape: {img.shape}"

    meta = {
        "mean":      list(_MEAN),
        "std":       list(_STD),
        "num_train": len(split_indices["train"]),
        "num_val":   len(split_indices["val"]),
        "num_test":  len(split_indices["test"]),
        "input_shape": [3, 32, 32],
    }
    logger.info(f"✅ preprocess — {meta}")
    return meta


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — train_model
# ─────────────────────────────────────────────────────────────────────────────
@step(name="train_model")
def train_model(
    data_dir: str,
    split_indices: Dict[str, List[int]],
    preprocess_meta: Dict[str, Any],
) -> Annotated[str, "model_checkpoint_path"]:
    """
    Train CIFAR-10 CNN.
    Logs params, metrics per epoch, and best checkpoint to MLflow.
    Returns path to the best checkpoint file.
    """
    cfg    = load_config(CONFIG_PATH)
    t_cfg  = cfg["training"]
    device = get_device()
    set_seed(cfg["project"]["seed"])
    logger.info(f"Training on: {device}")

    # ── Data loaders ────────────────────────────────────────────────────────
    full_train = datasets.CIFAR10(root=data_dir, train=True,  transform=TRAIN_TRANSFORM, download=False)
    full_val   = datasets.CIFAR10(root=data_dir, train=True,  transform=EVAL_TRANSFORM,  download=False)

    train_loader = DataLoader(
        Subset(full_train, split_indices["train"]),
        batch_size=t_cfg["batch_size"], shuffle=True,
        num_workers=t_cfg["num_workers"], pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        Subset(full_val, split_indices["val"]),
        batch_size=t_cfg["batch_size"], shuffle=False,
        num_workers=t_cfg["num_workers"],
    )

    # ── Model / optimiser / scheduler ───────────────────────────────────────
    model     = build_model(cfg).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=t_cfg["learning_rate"],
        weight_decay=t_cfg["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=t_cfg["epochs"]
    )
    criterion = nn.CrossEntropyLoss()

    # ── MLflow ───────────────────────────────────────────────────────────────
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])

    ckpt_dir  = Path("/app/models")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = str(ckpt_dir / "best_model.pth")
    best_acc  = 0.0
    patience  = t_cfg["early_stopping"]["patience"]
    no_improv = 0

    with mlflow.start_run(run_name="cnn-training") as run:
        # Log hyperparameters
        mlflow.log_params({
            "epochs":          t_cfg["epochs"],
            "batch_size":      t_cfg["batch_size"],
            "learning_rate":   t_cfg["learning_rate"],
            "weight_decay":    t_cfg["weight_decay"],
            "device":          str(device),
            "num_train":       len(split_indices["train"]),
            "num_val":         len(split_indices["val"]),
            "es_patience":     patience,
        })

        for epoch in range(1, t_cfg["epochs"] + 1):
            # ── Train ────────────────────────────────────────────────────────
            model.train()
            t_loss, t_correct = 0.0, 0
            for imgs, lbls in tqdm(train_loader, desc=f"Ep {epoch} train", leave=False):
                imgs, lbls = imgs.to(device), lbls.to(device)
                optimizer.zero_grad()
                logits = model(imgs)
                loss   = criterion(logits, lbls)
                loss.backward()
                optimizer.step()
                t_loss   += loss.item() * imgs.size(0)
                t_correct += (logits.argmax(1) == lbls).sum().item()

            t_loss /= len(split_indices["train"])
            t_acc   = t_correct / len(split_indices["train"])

            # ── Validate ─────────────────────────────────────────────────────
            model.eval()
            v_loss, v_correct = 0.0, 0
            with torch.no_grad():
                for imgs, lbls in val_loader:
                    imgs, lbls = imgs.to(device), lbls.to(device)
                    logits = model(imgs)
                    v_loss   += criterion(logits, lbls).item() * imgs.size(0)
                    v_correct += (logits.argmax(1) == lbls).sum().item()

            v_loss /= len(split_indices["val"])
            v_acc   = v_correct / len(split_indices["val"])
            scheduler.step()

            metrics = {
                "train_loss": round(t_loss, 5),
                "train_acc":  round(t_acc, 5),
                "val_loss":   round(v_loss, 5),
                "val_acc":    round(v_acc, 5),
                "lr":         round(scheduler.get_last_lr()[0], 7),
            }
            mlflow.log_metrics(metrics, step=epoch)

            logger.info(
                f"Epoch {epoch:3d}/{t_cfg['epochs']} | "
                f"train loss={t_loss:.4f} acc={t_acc:.4f} | "
                f"val   loss={v_loss:.4f} acc={v_acc:.4f}"
            )

            # ── Checkpoint ────────────────────────────────────────────────────
            if v_acc > best_acc + t_cfg["early_stopping"].get("min_delta", 0):
                best_acc  = v_acc
                no_improv = 0
                torch.save({
                    "epoch":              epoch,
                    "model_state_dict":   model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_acc":            v_acc,
                    "run_id":             run.info.run_id,
                    "cfg":                cfg,
                }, best_ckpt)
                mlflow.log_artifact(best_ckpt, artifact_path="checkpoints")
                logger.info(f"  📦 New best saved (val_acc={v_acc:.4f})")
            else:
                no_improv += 1
                if no_improv >= patience:
                    logger.info(f"⏹  Early stopping triggered at epoch {epoch}")
                    break

        mlflow.log_metric("best_val_acc", best_acc)
        mlflow.set_tag("model_type", "CIFAR10CNN")

    logger.info(f"✅ train_model — best_val_acc={best_acc:.4f} → {best_ckpt}")
    return best_ckpt


# ─────────────────────────────────────────────────────────────────────────────
# STEP 6 — evaluate_model
# ─────────────────────────────────────────────────────────────────────────────
@step(name="evaluate_model")
def evaluate_model(
    data_dir: str,
    model_checkpoint_path: str,
    split_indices: Dict[str, List[int]],
) -> Annotated[Dict[str, float], "eval_metrics"]:
    """
    Full test-set evaluation.
    Logs metrics + confusion matrix + classification report to MLflow.
    """
    cfg    = load_config(CONFIG_PATH)
    device = get_device()

    # Load model
    model = build_model(cfg).to(device)
    ckpt  = torch.load(model_checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    test_ds     = datasets.CIFAR10(root=data_dir, train=False, transform=EVAL_TRANSFORM, download=False)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0)

    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for imgs, lbls in test_loader:
            logits = model(imgs.to(device))
            probs  = torch.softmax(logits, dim=1)
            all_preds.extend(logits.argmax(1).cpu().numpy())
            all_labels.extend(lbls.numpy())
            all_probs.extend(probs.cpu().numpy())

    acc       = float(accuracy_score(all_labels, all_preds))
    f1        = float(f1_score(all_labels, all_preds, average="weighted"))
    precision = float(precision_score(all_labels, all_preds, average="weighted", zero_division=0))
    recall    = float(recall_score(all_labels, all_preds, average="weighted", zero_division=0))
    cm        = confusion_matrix(all_labels, all_preds)

    metrics = {
        "test_accuracy":  acc,
        "test_f1":        f1,
        "test_precision": precision,
        "test_recall":    recall,
    }

    # ── Artifacts ────────────────────────────────────────────────────────────
    reports_dir = Path(cfg["monitoring"]["reports_dir"])
    ensure_dirs(str(reports_dir))

    # Confusion matrix JSON
    cm_json = str(reports_dir / "confusion_matrix.json")
    with open(cm_json, "w") as f:
        json.dump({"matrix": cm.tolist(), "classes": CIFAR10_CLASSES}, f)

    # Confusion matrix PNG
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
        fig, ax = plt.subplots(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=CIFAR10_CLASSES, yticklabels=CIFAR10_CLASSES, ax=ax)
        ax.set_xlabel("Predicted", fontsize=12)
        ax.set_ylabel("True", fontsize=12)
        ax.set_title(f"Confusion Matrix — Test Accuracy: {acc:.4f}", fontsize=14)
        fig.tight_layout()
        cm_png = str(reports_dir / "confusion_matrix.png")
        fig.savefig(cm_png, dpi=120)
        plt.close(fig)
    except Exception as e:
        logger.warning(f"Could not save confusion matrix plot: {e}")
        cm_png = None

    # Classification report text
    clf_txt = str(reports_dir / "classification_report.txt")
    with open(clf_txt, "w") as f:
        f.write(classification_report(all_labels, all_preds, target_names=CIFAR10_CLASSES))

    # ── Log to MLflow ─────────────────────────────────────────────────────────
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])
    with mlflow.start_run(run_name="evaluation"):
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(cm_json,  artifact_path="evaluation")
        mlflow.log_artifact(clf_txt,  artifact_path="evaluation")
        if cm_png:
            mlflow.log_artifact(cm_png, artifact_path="evaluation")

    logger.info(f"✅ evaluate_model — {metrics}")
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# STEP 7 — register_model
# ─────────────────────────────────────────────────────────────────────────────
@step(name="register_model")
def register_model(
    data_dir: str,
    model_checkpoint_path: str,
    eval_metrics: Dict[str, float],
) -> Annotated[str, "registered_model_version"]:
    """Register the trained CNN in the MLflow Model Registry."""
    cfg    = load_config(CONFIG_PATH)
    device = get_device()

    model = build_model(cfg).to(device)
    ckpt  = torch.load(model_checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Build sample input for MLflow signature inference
    test_ds    = datasets.CIFAR10(root=data_dir, train=False, transform=EVAL_TRANSFORM, download=False)
    sample_in  = test_ds[0][0].unsqueeze(0).numpy()         # (1,3,32,32)
    with torch.no_grad():
        sample_out = model(torch.tensor(sample_in).to(device)).cpu().numpy()
    signature = infer_signature(sample_in, sample_out)

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])

    with mlflow.start_run(run_name="model-registration") as run:
        model_info = mlflow.pytorch.log_model(
            pytorch_model=model,
            artifact_path="model",
            signature=signature,
            registered_model_name=cfg["mlflow"]["model_name"],
            pip_requirements=["torch", "torchvision"],
        )
        mlflow.log_metrics(eval_metrics)
        mlflow.log_dict(
            {"classes": CIFAR10_CLASSES, "num_classes": 10},
            artifact_file="metadata/classes.json",
        )
        mlflow.set_tag("stage", "registered")

    version = str(getattr(model_info, "registered_model_version", None) or "1")
    logger.info(f"✅ register_model — {cfg['mlflow']['model_name']} v{version}")
    return version


# ─────────────────────────────────────────────────────────────────────────────
# STEP 8 — export_model
# ─────────────────────────────────────────────────────────────────────────────
@step(name="export_model")
def export_model(
    model_checkpoint_path: str,
    registered_model_version: str,
) -> Annotated[str, "export_dir"]:
    """
    Export model in serving-ready formats:
      • TorchScript (.pt)  — for Python / C++ serving
      • ONNX (.onnx)       — for cross-platform serving
    """
    cfg    = load_config(CONFIG_PATH)
    device = get_device()

    model = build_model(cfg).to(device)
    ckpt  = torch.load(model_checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    export_dir = Path("/app/models/export")
    export_dir.mkdir(parents=True, exist_ok=True)

    # ── TorchScript ───────────────────────────────────────────────────────────
    ts_path  = str(export_dir / "cifar10_cnn.pt")
    scripted = torch.jit.script(model)
    scripted.save(ts_path)
    logger.info(f"  TorchScript → {ts_path}")

    # ── ONNX ──────────────────────────────────────────────────────────────────
    onnx_path = str(export_dir / "cifar10_cnn.onnx")
    dummy     = torch.randn(1, 3, 32, 32).to(device)
    try:
        torch.onnx.export(
            model, dummy, onnx_path,
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
            opset_version=17,
            verbose=False,
        )
        logger.info(f"  ONNX       → {onnx_path}")
    except Exception as e:
        logger.warning(f"  ONNX export skipped: {e}")

    # ── Log to MLflow ─────────────────────────────────────────────────────────
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])
    with mlflow.start_run(run_name="model-export"):
        mlflow.log_artifact(ts_path, artifact_path="serving")
        if Path(onnx_path).exists():
            mlflow.log_artifact(onnx_path, artifact_path="serving")
        mlflow.log_params({
            "export_format":   "torchscript+onnx",
            "model_version":   registered_model_version,
        })

    logger.info(f"✅ export_model — {export_dir}")
    return str(export_dir)
