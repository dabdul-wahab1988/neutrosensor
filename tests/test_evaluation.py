from __future__ import annotations

import numpy as np

from neutrosense_npls.evaluation import exceedance_metrics, near_threshold_mae, reliability_adjusted_mae


def test_near_threshold_mae_nonnegative() -> None:
    y_true = np.array([20.0, 30.0, 40.0, 50.0])
    y_pred = np.array([22.0, 31.0, 43.0, 49.0])
    score = near_threshold_mae(y_true, y_pred, threshold=35.0, bandwidth=6.0)
    assert score >= 0.0


def test_exceedance_metrics_keys() -> None:
    y_true = np.array([20.0, 42.0, 50.0, 31.0, 39.0])
    y_pred = np.array([18.0, 44.0, 48.0, 29.0, 41.0])
    metrics = exceedance_metrics(y_true, y_pred, threshold=35.0)
    assert {"hit_rate", "false_alarm_rate", "precision", "recall"} <= set(metrics)


def test_reliability_adjusted_mae_nonnegative() -> None:
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.2, 1.8, 2.7])
    reliability = np.array([1.0, 0.6, 0.3])
    score = reliability_adjusted_mae(y_true, y_pred, reliability)
    assert score >= 0.0
