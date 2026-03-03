from __future__ import annotations

import numpy as np


def _chunk(values: np.ndarray, n_chunks: int) -> list[np.ndarray]:
    chunks = np.array_split(values, n_chunks)
    return [c for c in chunks if len(c) > 0]


def generate_blocked_splits(
    site_ids: np.ndarray,
    times: np.ndarray,
    mode: str = "combined",
    n_splits: int = 3,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate leakage-safe blocked splits by site/time group."""
    site = np.asarray(site_ids)
    time = np.asarray(times)
    if site.shape[0] != time.shape[0]:
        raise ValueError("site_ids and times must have same length.")
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")

    unique_sites = np.unique(site)
    unique_times = np.unique(time)
    site_chunks = _chunk(unique_sites, n_splits)
    time_chunks = _chunk(unique_times, n_splits)

    splits: list[tuple[np.ndarray, np.ndarray]] = []
    n = site.shape[0]
    all_idx = np.arange(n)

    if mode == "site":
        for s_chunk in site_chunks:
            test_mask = np.isin(site, s_chunk)
            test = all_idx[test_mask]
            train = all_idx[~test_mask]
            if len(test) > 0 and len(train) > 0:
                splits.append((train, test))
    elif mode == "time":
        for t_chunk in time_chunks:
            test_mask = np.isin(time, t_chunk)
            test = all_idx[test_mask]
            train = all_idx[~test_mask]
            if len(test) > 0 and len(train) > 0:
                splits.append((train, test))
    elif mode == "combined":
        k = min(len(site_chunks), len(time_chunks))
        for i in range(k):
            test_mask = np.isin(site, site_chunks[i]) | np.isin(time, time_chunks[i])
            test = all_idx[test_mask]
            train = all_idx[~test_mask]
            if len(test) > 0 and len(train) > 0:
                splits.append((train, test))
    else:
        raise ValueError("mode must be one of: site, time, combined.")

    if not splits:
        raise ValueError("No valid splits generated.")
    return splits
