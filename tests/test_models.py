from __future__ import annotations

import numpy as np

from neutrosense_npls.models import NPLSRegressor, PNPLSRegressor


def _toy_blocks(n: int = 80) -> tuple[dict[str, np.ndarray], np.ndarray]:
    rng = np.random.default_rng(123)
    x1 = rng.normal(size=(n, 3))
    x2 = rng.normal(size=(n, 2))
    y = 2.0 * x1[:, 0] - 1.5 * x2[:, 1] + rng.normal(scale=0.2, size=n)
    return {"iot": x1, "eo": x2}, y


def test_npls_weighted_fit_predict() -> None:
    blocks, y = _toy_blocks()
    w = np.linspace(0.5, 1.5, len(y))
    model = NPLSRegressor(n_components=2)
    model.fit(blocks, y, sample_weights=w)
    pred = model.predict(blocks)
    assert pred.shape == y.shape
    assert np.isfinite(pred).all()


def test_vip_and_block_contributions_generated() -> None:
    blocks, y = _toy_blocks()
    model = NPLSRegressor(n_components=2).fit(blocks, y)
    vip = model.vip_scores()
    contrib = model.block_contributions(blocks)
    assert vip.ndim == 1
    assert vip.size == 5
    assert set(contrib) == {"iot", "eo"}
    assert contrib["iot"].shape[0] == y.shape[0]


def test_pnpls_em_converges() -> None:
    blocks, y = _toy_blocks()
    X = np.hstack([blocks["iot"], blocks["eo"]])
    precision = np.ones_like(X)
    precision[:10, :2] = 0.2
    model = PNPLSRegressor(n_components=2, max_iter=8, tol=1e-6)
    model.fit(blocks, y, precision_weights=precision)
    assert model.n_iter_ >= 1
    assert len(model.objective_history_) >= 1
    assert np.isfinite(np.array(model.objective_history_)).all()
