from __future__ import annotations

import numpy as np


def near_threshold_mae(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float,
    bandwidth: float,
) -> float:
    """Compute MAE within a threshold neighborhood."""
    yt = np.asarray(y_true, dtype=float).reshape(-1)
    yp = np.asarray(y_pred, dtype=float).reshape(-1)
    mask = np.abs(yt - threshold) <= bandwidth
    if not np.any(mask):
        return float(np.mean(np.abs(yt - yp)))
    return float(np.mean(np.abs(yt[mask] - yp[mask])))


def exceedance_metrics(y_true: np.ndarray, y_pred: np.ndarray, threshold: float) -> dict[str, float]:
    """Compute exceedance decision metrics."""
    yt = np.asarray(y_true, dtype=float).reshape(-1) >= threshold
    yp = np.asarray(y_pred, dtype=float).reshape(-1) >= threshold

    tp = float(np.sum(yt & yp))
    fp = float(np.sum((~yt) & yp))
    fn = float(np.sum(yt & (~yp)))
    tn = float(np.sum((~yt) & (~yp)))

    hit_rate = tp / (tp + fn + 1e-12)
    false_alarm_rate = fp / (fp + tn + 1e-12)
    precision = tp / (tp + fp + 1e-12)
    recall = hit_rate
    return {
        "hit_rate": hit_rate,
        "false_alarm_rate": false_alarm_rate,
        "precision": precision,
        "recall": recall,
    }


def reliability_adjusted_mae(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    reliability: np.ndarray,
) -> float:
    """Compute reliability-weighted absolute error."""
    yt = np.asarray(y_true, dtype=float).reshape(-1)
    yp = np.asarray(y_pred, dtype=float).reshape(-1)
    rw = np.asarray(reliability, dtype=float).reshape(-1)
    if yt.shape != yp.shape or yt.shape != rw.shape:
        raise ValueError("y_true, y_pred, and reliability must share shape.")
    rw = np.clip(rw, 1e-8, None)
    rw = rw / np.mean(rw)
    return float(np.sum(rw * np.abs(yt - yp)) / np.sum(rw))
