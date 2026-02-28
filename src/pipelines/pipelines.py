"""
ZenML Pipeline Definitions
============================

training_pipeline  — 8 steps: ingest → validate → split → preprocess →
                               train → evaluate → register → export

monitoring_pipeline — 4 steps: collect → evidently → trigger → store
"""
from zenml import pipeline

from src.steps.training_steps import (
    evaluate_model,
    export_model,
    ingest_data,
    preprocess,
    register_model,
    split_data,
    train_model,
    validate_data,
)
from src.steps.monitoring_steps import (
    collect_inference_data,
    run_evidently_report,
    store_monitoring_artifacts,
    trigger_decision,
)


@pipeline(name="training_pipeline", enable_cache=False)
def training_pipeline() -> None:
    """
    End-to-end CIFAR-10 CNN training pipeline.

    DAG:
        ingest_data
            └─► validate_data
                    └─► split_data
                            └─► preprocess
                                    └─► train_model
                                            └─► evaluate_model
                                                    └─► register_model
                                                            └─► export_model
    """
    data_dir       = ingest_data()
    data_valid     = validate_data(data_dir)
    split_indices  = split_data(data_dir, data_valid)
    preproc_meta   = preprocess(data_dir, split_indices)
    ckpt_path      = train_model(data_dir, split_indices, preproc_meta)
    eval_metrics   = evaluate_model(data_dir, ckpt_path, split_indices)
    model_version  = register_model(data_dir, ckpt_path, eval_metrics)
    _export_dir    = export_model(ckpt_path, model_version)


@pipeline(name="monitoring_pipeline", enable_cache=False)
def monitoring_pipeline() -> None:
    """
    Drift detection and auto-retrain trigger pipeline.

    DAG:
        collect_inference_data
            └─► run_evidently_report
                    └─► trigger_decision
                            └─► store_monitoring_artifacts
    """
    inference_data  = collect_inference_data()
    drift_results   = run_evidently_report(inference_data)
    trigger_output  = trigger_decision(drift_results)
    _summary        = store_monitoring_artifacts(drift_results, trigger_output)
