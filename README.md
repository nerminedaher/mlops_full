# CIFAR-10 CNN Classifier — Full MLOps on Docker Compose

> **All required tools:** Git · DVC · MLflow · ZenML · Evidently · Docker Compose

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────────────┐
│                           Docker Compose Network: mlops                  │
│                                                                          │
│  ┌──────────┐   ┌──────────┐   ┌──────────────┐   ┌──────────────────┐  │
│  │  MinIO   │   │PostgreSQL│   │    MLflow    │   │     ZenML        │  │
│  │S3 Remote │   │  :5432   │   │  Tracking    │   │  Orchestration   │  │
│  │:9000/9001│   │          │   │    :5000     │   │     :8080        │  │
│  └────┬─────┘   └────┬─────┘   └──────┬───────┘   └────────┬─────────┘  │
│       │              │                │                     │            │
│       └──────────────┴────────────────┴─────────────────────┘            │
│                              mlops bridge network                        │
│                                      │                                   │
│  ┌───────────────────────────────────┼──────────────────────────────┐   │
│  │           Pipeline Containers (trainer / monitor)                 │   │
│  │                                   │                               │   │
│  │  ZenML training_pipeline (8 steps):                               │   │
│  │    ingest_data ──► validate_data ──► split_data ──► preprocess    │   │
│  │    ──► train_model ──► evaluate_model ──► register_model          │   │
│  │    ──► export_model                                               │   │
│  │                                                                   │   │
│  │  ZenML monitoring_pipeline (4 steps):                             │   │
│  │    collect_inference_data ──► run_evidently_report                │   │
│  │    ──► trigger_decision ──► store_monitoring_artifacts            │   │
│  │    └──► (if drift) → re-run training_pipeline                     │   │
│  └───────────────────────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## Prerequisites

| Tool | Min Version |
|------|-------------|
| Docker | 24.x |
| Docker Compose | 2.20+ |
| Git | 2.x |
| Make | any (optional) |

---

## Quickstart — 4 Commands

```bash
# 1. Clone
git clone <your-repo-url>
cd cifar10-mlops

# 2. Start all infrastructure
make up
# (or: docker compose up -d minio postgres minio-init mlflow zenml)

# 3. Run training pipeline
make train
# (or: docker compose --profile training up trainer --abort-on-container-exit)

# 4. Run monitoring + drift detection (auto-retrains if drift is found)
make monitor
# (or: docker compose --profile monitoring up monitor --abort-on-container-exit)
```

---

## Service URLs

| Service | URL | Credentials |
|---------|-----|-------------|
| **MLflow UI** | http://localhost:5000 | — |
| **MinIO Console** | http://localhost:9001 | `minioadmin` / `minioadmin123` |
| **ZenML Dashboard** | http://localhost:8080 | `admin` / `admin` |

---

## Step-by-Step Commands

### 1. Start infrastructure

```bash
make up
```

Wait ~30–60 seconds for all services to pass health checks:

```bash
make ps
# All services should show "healthy"
```

### 2. (Optional) Initialise DVC and push data

The pipeline will auto-download CIFAR-10 via torchvision.
To also version it with DVC:

```bash
# Inside the trainer container or on host with DVC installed:
dvc repro                             # download data via DVC pipeline stage
dvc push                              # push to MinIO remote (s3://dvc-bucket/data)
```

The DVC remote is pre-configured in `.dvc/config` to point at MinIO (`http://localhost:9000`).

### 3. Run training pipeline

```bash
make train
```

This runs the **8-step ZenML training pipeline** inside the `trainer` container:

| Step | Description |
|------|-------------|
| `ingest_data` | Pull data via DVC or download via torchvision |
| `validate_data` | Verify 50k train / 10k test samples, check classes |
| `split_data` | Stratified 80/10/10 train/val/test split |
| `preprocess` | Define augmentation transforms, validate (3,32,32) shapes |
| `train_model` | Train CNN — logs loss/acc per epoch to MLflow |
| `evaluate_model` | Test accuracy, F1, confusion matrix → MLflow artifacts |
| `register_model` | Register in MLflow Model Registry |
| `export_model` | Save TorchScript (.pt) + ONNX for serving |

View run in MLflow: **http://localhost:5000**

### 4. Run monitoring pipeline

```bash
make monitor
```

This runs the **4-step ZenML monitoring pipeline** inside the `monitor` container:

| Step | Description |
|------|-------------|
| `collect_inference_data` | Build reference + current feature DataFrames |
| `run_evidently_report` | Generate HTML drift & classification reports |
| `trigger_decision` | Compare drift_share vs threshold → write retrain flag |
| `store_monitoring_artifacts` | Log all metrics + HTML reports to MLflow |

If drift is detected (`drift_share > 0.15`), the monitoring container automatically triggers `training_pipeline()`.

Evidently HTML reports are saved to:
- `reports/drift_report_<timestamp>.html`
- `reports/classification_report_<timestamp>.html`

And logged to MLflow under the **`cifar10-monitoring`** experiment.

### 5. View results

```bash
# MLflow experiments and model registry
open http://localhost:5000

# ZenML pipeline DAG and run history
open http://localhost:8080

# Local reports
ls reports/
```

---

## Project Structure

```
cifar10-mlops/
│
├── docker-compose.yml              ← All 7 services
├── Makefile                        ← Convenience commands
├── requirements.txt                ← Python deps for pipeline containers
├── dvc.yaml                        ← DVC pipeline (data download stage)
├── .dvc/config                     ← DVC remote → MinIO s3://dvc-bucket/data
├── .gitignore
│
├── configs/
│   └── config.yaml                 ← All hyperparameters, paths, thresholds
│
├── docker/
│   ├── mlflow/Dockerfile           ← MLflow server image
│   ├── zenml/Dockerfile            ← ZenML server image
│   └── pipeline/Dockerfile         ← Training + monitoring runner image
│
├── scripts/
│   └── init_db.sql                 ← Creates mlflow + zenml PostgreSQL DBs
│
├── src/
│   ├── models/
│   │   └── cnn.py                  ← CIFAR10CNN architecture (3 conv blocks)
│   │
│   ├── steps/
│   │   ├── training_steps.py       ← 8 @step functions (ZenML)
│   │   └── monitoring_steps.py     ← 4 @step functions (ZenML)
│   │
│   ├── pipelines/
│   │   └── pipelines.py            ← @pipeline: training + monitoring
│   │
│   ├── utils/
│   │   ├── helpers.py              ← load_config, get_device, set_seed …
│   │   └── zenml_setup.py          ← ZenML stack registration helper
│   │
│   ├── run_training.py             ← Training container entry point
│   └── run_monitoring.py           ← Monitoring container entry point
│
├── data/                           ← CIFAR-10 (DVC-tracked, NOT in Git)
├── models/                         ← Checkpoints + serving exports
└── reports/                        ← Evidently HTML reports + JSON metrics
```

---

## CNN Architecture

```
Input (B, 3, 32, 32)
│
├─ ConvBlock-1 : Conv(3→32)×2 + MaxPool2d  →  (B, 32, 16, 16)  Dropout2d(0.10)
├─ ConvBlock-2 : Conv(32→64)×2 + MaxPool2d →  (B, 64, 8, 8)   Dropout2d(0.20)
├─ ConvBlock-3 : Conv(64→128)×2 + MaxPool2d → (B, 128, 4, 4)  Dropout2d(0.30)
│  (each Conv layer: Conv2d + BatchNorm2d + ReLU)
│
├─ Flatten → (B, 2048)
├─ Linear(2048→512) + BatchNorm1d + ReLU + Dropout(0.3)
├─ Linear(512→256)  + BatchNorm1d + ReLU + Dropout(0.3)
└─ Linear(256→10)   → logits
```

Expected test accuracy: **~83–87 %** after 20 epochs.

---

## DVC Data Versioning

```bash
# Configure remote for local access (outside Docker)
dvc remote modify minio-local endpointurl http://localhost:9000

# Download and track data
dvc repro          # runs download_cifar10 stage
dvc add data/cifar-10-batches-py

# Commit DVC files (not raw data!)
git add data/cifar-10-batches-py.dvc dvc.lock .gitignore
git commit -m "track CIFAR-10 with DVC"

# Push data to MinIO remote
dvc push --remote minio-local
```

---

## Configuration (`configs/config.yaml`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `training.epochs` | 20 | Max training epochs |
| `training.batch_size` | 128 | Mini-batch size |
| `training.learning_rate` | 0.001 | Initial LR (cosine decay) |
| `training.early_stopping.patience` | 5 | Epochs without improvement |
| `monitoring.drift_threshold` | 0.15 | Fraction of drifted columns to trigger retrain |
| `monitoring.reference_window` | 1000 | Reference sample count |
| `monitoring.current_window` | 500 | Current sample count |
| `monitoring.retrain_on_drift` | true | Auto-retrain when drift found |

---

## MLflow Experiments

| Experiment | Contents |
|-----------|---------|
| `cifar10-classification` | Training params, per-epoch metrics, confusion matrix, model registry |
| `cifar10-monitoring` | Drift metrics, Evidently HTML reports, retrain decision |

---

## Stopping Everything

```bash
make down           # stop containers, keep volumes
make clean          # stop containers + delete volumes + generated files
```

---

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `minio-init` exits with error | Check MinIO is healthy: `docker compose ps minio` |
| ZenML healthcheck fails | Increase start_period in compose or run `docker compose logs zenml` |
| Training OOM | Reduce `training.batch_size` to 64 in config.yaml |
| DVC push auth error | Confirm MinIO is running and buckets were created by `minio-init` |
| `trainer` can't reach MLflow | Ensure `make up` was run and mlflow shows as healthy |

---

## License

