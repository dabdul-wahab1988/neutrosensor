from __future__ import annotations

import numpy as np

from neutrosense_npls.quality import (
    build_precision_weights,
    build_sample_weights,
    compute_tif_from_qc,
)


def test_tif_channel_bounds() -> None:
    qc = np.array([0.1, 0.4, 0.6, 0.9])
    t, i, f = compute_tif_from_qc(qc)
    for arr in (t, i, f):
        assert np.all(arr >= 0.0)
        assert np.all(arr <= 1.0)


def test_sample_weights_are_normalized() -> None:
    t = np.array([0.9, 0.6, 0.4, 0.2])
    i = np.array([0.1, 0.2, 0.4, 0.6])
    f = np.array([0.0, 0.2, 0.5, 0.9])
    w = build_sample_weights(t, i, f)
    assert np.isclose(np.mean(w), 1.0, atol=1e-6)
    assert np.all(w > 0.0)


def test_precision_weights_bounded() -> None:
    f = np.array([[0.0, 0.4], [0.8, 1.0]])
    p = build_precision_weights(f)
    assert p.shape == f.shape
    assert np.all((p >= 0.05) & (p <= 1.0))
