from __future__ import annotations

import numpy as np
import pytest

from neutrosense_npls.data import align_blocks


def test_align_blocks_validates_equal_rows() -> None:
    blocks = {"a": np.ones((10, 2)), "b": np.ones((10, 3))}
    out = align_blocks(blocks)
    assert out["a"].shape == (10, 2)
    assert out["b"].shape == (10, 3)


def test_align_blocks_raises_on_row_mismatch() -> None:
    blocks = {"a": np.ones((10, 2)), "b": np.ones((9, 3))}
    with pytest.raises(ValueError):
        align_blocks(blocks)
