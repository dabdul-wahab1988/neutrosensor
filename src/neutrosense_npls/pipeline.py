from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .artifacts import generate_manuscript_artifacts
from .evaluation import exceedance_metrics, near_threshold_mae, reliability_adjusted_mae
from .logging_utils import log_run_event, log_stat_event
from .models import NPLSRegressor, PNPLSRegressor
from .quality import build_precision_weights, build_sample_weights, compute_tif_from_qc
from .splits import generate_blocked_splits


@dataclass
class PipelineConfig:
    output_dir: str = "outputs"
    log_dir: str = "logs"
    artifacts_dir: str = "manuscript/artifacts"
    model_variant: str = "npls"
    threshold: float = 35.0
    random_seed: int = 42


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def run_demo_pipeline(config: PipelineConfig) -> dict[str, float]:
    """Run a complete synthetic workflow for validation and demonstration."""
    rng = np.random.default_rng(config.random_seed)
    n = 120
    site_ids = np.array([f"S{i % 6}" for i in range(n)])
    times = np.array([f"T{i % 12}" for i in range(n)])

    x_iot = rng.normal(size=(n, 4))
    x_eo = rng.normal(size=(n, 5))
    x_met = rng.normal(size=(n, 3))
    signal = 0.8 * x_iot[:, 0] - 0.5 * x_eo[:, 1] + 0.6 * x_met[:, 2]
    y = signal * 10 + 30 + rng.normal(scale=2.5, size=n)

    qc = np.clip(rng.beta(2.0, 5.0, size=(n, 1)), 0.0, 1.0)
    truth, indeterminacy, falsity = compute_tif_from_qc(qc)
    sample_weights = build_sample_weights(truth, indeterminacy, falsity)

    blocks = {"iot": x_iot, "eo": x_eo, "met": x_met}
    splits = generate_blocked_splits(site_ids, times, mode="combined", n_splits=3)
    train_idx, test_idx = splits[0]

    run_id = str(uuid.uuid4())

    start = datetime.now(timezone.utc)
    if config.model_variant == "pnpls":
        X_full = np.hstack([x_iot, x_eo, x_met])
        precision = build_precision_weights(np.repeat(falsity, X_full.shape[1], axis=1))
        model = PNPLSRegressor(n_components=2, max_iter=10, tol=1e-6)
        model.fit(
            {k: v[train_idx] for k, v in blocks.items()},
            y[train_idx],
            precision_weights=precision[train_idx],
        )
    else:
        model = NPLSRegressor(n_components=2)
        model.fit({k: v[train_idx] for k, v in blocks.items()}, y[train_idx], sample_weights[train_idx])

    preds = model.predict({k: v[test_idx] for k, v in blocks.items()})
    mae = float(np.mean(np.abs(y[test_idx] - preds)))
    near_mae = near_threshold_mae(y[test_idx], preds, threshold=config.threshold, bandwidth=5.0)
    exceed = exceedance_metrics(y[test_idx], preds, threshold=config.threshold)
    rel_mae = reliability_adjusted_mae(y[test_idx], preds, sample_weights[test_idx])
    duration_ms = int((datetime.now(timezone.utc) - start).total_seconds() * 1000)

    run_event = {
        "run_id": run_id,
        "timestamp_utc": _utc_now(),
        "stage": "pipeline_demo",
        "status": "success",
        "duration_ms": duration_ms,
        "data_snapshot_id": "synthetic-v1",
        "model_variant": config.model_variant,
    }
    log_run_event(config.log_dir, run_event)

    stat_events = [
        {"metric_name": "mae", "metric_value": mae},
        {"metric_name": "near_threshold_mae", "metric_value": near_mae},
        {"metric_name": "hit_rate", "metric_value": exceed["hit_rate"]},
        {"metric_name": "false_alarm_rate", "metric_value": exceed["false_alarm_rate"]},
        {"metric_name": "reliability_adjusted_mae", "metric_value": rel_mae},
    ]
    for item in stat_events:
        stat_event = {
            "run_id": run_id,
            "metric_name": item["metric_name"],
            "metric_value": item["metric_value"],
            "split_type": "combined",
            "sample_size": int(len(test_idx)),
        }
        log_stat_event(config.log_dir, stat_event)

    summary = {
        "mae": mae,
        "near_threshold_mae": near_mae,
        "hit_rate": exceed["hit_rate"],
        "false_alarm_rate": exceed["false_alarm_rate"],
        "reliability_adjusted_mae": rel_mae,
    }
    artifact_paths = generate_manuscript_artifacts(config.artifacts_dir, summary)
    output = {
        "run_id": run_id,
        "model_variant": config.model_variant,
        "summary": summary,
        "artifacts": artifact_paths,
    }

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "demo_summary.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    return summary
