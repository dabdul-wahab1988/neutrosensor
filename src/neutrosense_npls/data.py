from __future__ import annotations

from typing import Dict

import numpy as np


def align_blocks(blocks: Dict[str, np.ndarray], required_rows: int | None = None) -> Dict[str, np.ndarray]:
    """Validate and return aligned predictor blocks.

    Args:
        blocks: Named matrix blocks keyed by modality.
        required_rows: Optional explicit row-count requirement.

    Returns:
        Dictionary of validated 2D numpy arrays.

    Raises:
        ValueError: If block map is empty, dimensions are invalid, or row counts mismatch.
    """
    if not blocks:
        raise ValueError("At least one block is required.")

    aligned: Dict[str, np.ndarray] = {}
    row_counts: list[int] = []
    for name, block in blocks.items():
        arr = np.asarray(block, dtype=float)
        if arr.ndim != 2:
            raise ValueError(f"Block '{name}' must be 2D; got ndim={arr.ndim}.")
        aligned[name] = arr
        row_counts.append(arr.shape[0])

    if len(set(row_counts)) != 1:
        raise ValueError(f"All blocks must share same row count; got {row_counts}.")

    rows = row_counts[0]
    if required_rows is not None and rows != required_rows:
        raise ValueError(f"Expected {required_rows} rows, got {rows}.")

    return aligned
