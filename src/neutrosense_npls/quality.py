from __future__ import annotations

import numpy as np


def _clip01(values: np.ndarray) -> np.ndarray:
    return np.clip(values, 0.0, 1.0)


def compute_tif_from_qc(
    qc_score: np.ndarray,
    uncertain_threshold: float = 0.5,
    invalid_threshold: float = 0.8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert normalized QC scores into truth/indeterminacy/falsity channels.

    Lower QC score means more reliable observation.
    """
    score = _clip01(np.asarray(qc_score, dtype=float))

    falsity = _clip01((score - uncertain_threshold) / max(1e-8, invalid_threshold - uncertain_threshold))
    truth = _clip01(1.0 - score)
    # Indeterminacy peaks around the uncertain threshold.
    indeterminacy = _clip01(1.0 - np.abs(score - uncertain_threshold) / max(1e-8, uncertain_threshold))
    # Keep channels coherent when falsity saturates.
    truth = np.where(falsity >= 0.99, 0.0, truth)
    return truth, indeterminacy, falsity


def normalize_weights(
    weights: np.ndarray,
    floor: float = 0.1,
    cap: float = 5.0,
    mean_target: float = 1.0,
) -> np.ndarray:
    """Clip and normalize weights to stable mean scale."""
    arr = np.asarray(weights, dtype=float)
    arr = np.clip(arr, floor, cap)
    mean = float(np.mean(arr))
    if mean <= 1e-12:
        return np.full_like(arr, mean_target)
    return arr * (mean_target / mean)


def build_sample_weights(
    truth: np.ndarray,
    indeterminacy: np.ndarray,
    falsity: np.ndarray,
    alpha: float = 0.7,
    beta: float = 1.2,
    floor: float = 0.1,
    cap: float = 5.0,
) -> np.ndarray:
    """Build sample-level reliability weights from T/I/F channels."""
    t = np.asarray(truth, dtype=float)
    i = np.asarray(indeterminacy, dtype=float)
    f = np.asarray(falsity, dtype=float)
    if not (t.shape == i.shape == f.shape):
        raise ValueError("truth, indeterminacy, and falsity must share the same shape.")

    raw = t * np.exp(-alpha * i - beta * f)
    if raw.ndim > 1:
        raw = np.mean(raw, axis=1)
    return normalize_weights(raw, floor=floor, cap=cap, mean_target=1.0)


def build_precision_weights(
    falsity: np.ndarray,
    gamma: float = 3.0,
    floor: float = 0.05,
    cap: float = 1.0,
) -> np.ndarray:
    """Build element-wise precision weights from falsity."""
    f = _clip01(np.asarray(falsity, dtype=float))
    raw = np.exp(-gamma * f)
    return np.clip(raw, floor, cap)
