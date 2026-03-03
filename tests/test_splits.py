from __future__ import annotations

import numpy as np

from neutrosense_npls.splits import generate_blocked_splits


def test_generate_blocked_splits_no_overlap_combined() -> None:
    n = 60
    site = np.array([f"S{i % 5}" for i in range(n)])
    time = np.array([f"T{i % 10}" for i in range(n)])
    splits = generate_blocked_splits(site, time, mode="combined", n_splits=3)
    assert len(splits) > 0
    for train, test in splits:
        assert len(np.intersect1d(train, test)) == 0
