from __future__ import annotations

import numpy as np

from neutrosense_npls.drift import DriftMonitor


def test_drift_monitor_falsity_in_bounds() -> None:
    monitor = DriftMonitor(window=5, drift_threshold=1.5)
    rng = np.random.default_rng(0)
    for i in range(10):
        residuals = rng.normal(loc=0.0 if i < 5 else 2.0, scale=0.5, size=20)
        event = monitor.update(timestamp=f"2026-03-03T00:00:{i:02d}Z", residuals=residuals)
        assert 0.0 <= float(event["falsity_score"]) <= 1.0
