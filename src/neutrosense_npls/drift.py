from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque

import numpy as np


@dataclass
class DriftMonitor:
    """Rolling residual monitor that emits falsity-style drift scores."""

    window: int = 20
    drift_threshold: float = 1.5
    history: list[dict[str, float | str]] = field(default_factory=list)
    _rolling: Deque[float] = field(default_factory=deque)
    _baseline: float | None = None

    def update(
        self,
        timestamp: str,
        residuals: np.ndarray,
        block_weights: dict[str, float] | None = None,
    ) -> dict[str, float | str]:
        abs_mean = float(np.mean(np.abs(np.asarray(residuals, dtype=float).reshape(-1))))

        self._rolling.append(abs_mean)
        while len(self._rolling) > self.window:
            self._rolling.popleft()

        if self._baseline is None and len(self._rolling) == self.window:
            self._baseline = float(np.mean(self._rolling))
        if self._baseline is None:
            self._baseline = max(abs_mean, 1e-8)

        rolling_mean = float(np.mean(self._rolling))
        drift_score = rolling_mean / max(1e-8, self._baseline)
        falsity = float(np.clip((drift_score - 1.0) / max(1e-8, self.drift_threshold - 1.0), 0.0, 1.0))

        event: dict[str, float | str] = {
            "timestamp": timestamp,
            "rolling_residual": rolling_mean,
            "baseline_residual": self._baseline,
            "drift_score": drift_score,
            "falsity_score": falsity,
        }
        if block_weights:
            event["mean_block_weight"] = float(np.mean(list(block_weights.values())))
        self.history.append(event)
        return event
