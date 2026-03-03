from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from .data import align_blocks


def _as_2d_y(y: np.ndarray) -> np.ndarray:
    arr = np.asarray(y, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError("y must be 1D or 2D.")
    return arr


def _weighted_mean(matrix: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return np.average(matrix, axis=0, weights=weights)


@dataclass
class _BlockInfo:
    start: int
    end: int


class NPLSRegressor:
    """Reliability-weighted PLS regressor for multi-block predictors."""

    def __init__(self, n_components: int = 2, tol: float = 1e-8, max_iter: int = 500) -> None:
        self.n_components = int(n_components)
        self.tol = float(tol)
        self.max_iter = int(max_iter)

        self.fitted_ = False
        self.block_slices_: Dict[str, _BlockInfo] = {}

    def _concat_blocks(self, X_blocks: Dict[str, np.ndarray]) -> np.ndarray:
        aligned = align_blocks(X_blocks)
        parts: list[np.ndarray] = []
        self.block_slices_.clear()
        start = 0
        for name, block in aligned.items():
            end = start + block.shape[1]
            self.block_slices_[name] = _BlockInfo(start=start, end=end)
            parts.append(block)
            start = end
        return np.hstack(parts)

    def fit(
        self,
        X_blocks: Dict[str, np.ndarray],
        y: np.ndarray,
        sample_weights: np.ndarray | None = None,
    ) -> "NPLSRegressor":
        X = self._concat_blocks(X_blocks)
        Y = _as_2d_y(y)
        if X.shape[0] != Y.shape[0]:
            raise ValueError("X and y row counts must match.")

        n_samples, n_features = X.shape
        max_components = max(1, min(n_samples - 1, n_features))
        n_comp = min(self.n_components, max_components)

        if sample_weights is None:
            w = np.ones(n_samples, dtype=float)
        else:
            w = np.asarray(sample_weights, dtype=float).reshape(-1)
            if w.shape[0] != n_samples:
                raise ValueError("sample_weights length must equal sample count.")
            w = np.clip(w, 1e-8, None)
            w = w / np.mean(w)

        self.x_mean_ = _weighted_mean(X, w)
        self.y_mean_ = _weighted_mean(Y, w)

        Xc = X - self.x_mean_
        Yc = Y - self.y_mean_
        ws = np.sqrt(w).reshape(-1, 1)
        Xw = Xc * ws
        Yw = Yc * ws

        eps = 1e-12
        Xres = Xw.copy()
        Yres = Yw.copy()

        T = np.zeros((n_samples, n_comp))
        P = np.zeros((n_features, n_comp))
        W = np.zeros((n_features, n_comp))
        Q = np.zeros((Y.shape[1], n_comp))

        for h in range(n_comp):
            u = Yres[:, [0]].copy()
            for _ in range(self.max_iter):
                w_vec = Xres.T @ u
                norm_w = float(np.linalg.norm(w_vec))
                if norm_w <= eps:
                    break
                w_vec = w_vec / norm_w
                t = Xres @ w_vec
                denom_t = float((t.T @ t).item()) + eps
                q_vec = (Yres.T @ t) / denom_t
                denom_q = float(np.linalg.norm(q_vec)) + eps
                q_vec = q_vec / denom_q
                u_new = Yres @ q_vec
                if float(np.linalg.norm(u_new - u)) < self.tol:
                    u = u_new
                    break
                u = u_new

            t = Xres @ w_vec
            denom_t = float((t.T @ t).item()) + eps
            p_vec = (Xres.T @ t) / denom_t
            q_vec = (Yres.T @ t) / denom_t

            Xres = Xres - t @ p_vec.T
            Yres = Yres - t @ q_vec.T

            T[:, h] = t.ravel()
            P[:, h] = p_vec.ravel()
            W[:, h] = w_vec.ravel()
            Q[:, h] = q_vec.ravel()

        self.x_scores_ = T
        self.x_loadings_ = P
        self.x_weights_ = W
        self.y_loadings_ = Q

        ptw = P.T @ W
        ptw_inv = np.linalg.pinv(ptw)
        self.coef_ = W @ ptw_inv @ Q.T
        self.n_components_ = n_comp
        self.sample_weights_ = w
        self.fitted_ = True
        return self

    def predict(self, X_blocks: Dict[str, np.ndarray]) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("Model is not fitted.")
        X = self._concat_blocks(X_blocks)
        pred = (X - self.x_mean_) @ self.coef_ + self.y_mean_
        if pred.shape[1] == 1:
            return pred.ravel()
        return pred

    def vip_scores(self) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("Model is not fitted.")
        T = self.x_scores_
        W = self.x_weights_
        Q = self.y_loadings_

        p = W.shape[0]
        h = W.shape[1]
        # Component-wise explained response energy approximation.
        ssy = np.sum(T**2, axis=0) * np.sum(Q**2, axis=0)
        total_ssy = float(np.sum(ssy)) + 1e-12
        weights = np.zeros(p)
        for j in range(p):
            value = 0.0
            for comp in range(h):
                w_comp = W[:, comp]
                norm_sq = float(np.sum(w_comp**2)) + 1e-12
                value += float(ssy[comp]) * (W[j, comp] ** 2) / norm_sq
            weights[j] = np.sqrt(p * value / total_ssy)
        return weights

    def block_contributions(self, X_blocks: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        if not self.fitted_:
            raise RuntimeError("Model is not fitted.")
        X = self._concat_blocks(X_blocks)
        centered = X - self.x_mean_
        out: Dict[str, np.ndarray] = {}
        for name, info in self.block_slices_.items():
            sl = slice(info.start, info.end)
            contribution = centered[:, sl] @ self.coef_[sl, :]
            if contribution.shape[1] == 1:
                out[name] = contribution.ravel()
            else:
                out[name] = contribution
        return out


class PNPLSRegressor(NPLSRegressor):
    """Element-wise precision weighted extension with EM-style updates."""

    def __init__(
        self,
        n_components: int = 2,
        max_iter: int = 20,
        tol: float = 1e-5,
    ) -> None:
        super().__init__(n_components=n_components, tol=1e-8, max_iter=500)
        self.outer_max_iter = int(max_iter)
        self.outer_tol = float(tol)

    def fit(
        self,
        X_blocks: Dict[str, np.ndarray],
        y: np.ndarray,
        precision_weights: np.ndarray | None = None,
    ) -> "PNPLSRegressor":
        X = self._concat_blocks(X_blocks)
        Y = _as_2d_y(y)
        if X.shape[0] != Y.shape[0]:
            raise ValueError("X and y row counts must match.")

        n_samples, n_features = X.shape
        obs = np.asarray(X, dtype=float)

        if precision_weights is None:
            precision = np.ones_like(obs, dtype=float)
        else:
            precision = np.asarray(precision_weights, dtype=float)
            if precision.shape != obs.shape:
                raise ValueError("precision_weights must have same shape as concatenated X.")
            precision = np.clip(precision, 0.01, 1.0)

        missing_mask = np.isnan(obs)
        col_means = np.nanmean(obs, axis=0)
        col_means = np.where(np.isnan(col_means), 0.0, col_means)
        X_work = np.where(missing_mask, col_means, obs)

        objective_history: list[float] = []

        for _ in range(self.outer_max_iter):
            row_weights = np.mean(precision, axis=1)
            super().fit(self._split_back(X_work), Y, sample_weights=row_weights)
            X_hat = self.x_scores_ @ self.x_loadings_.T + self.x_mean_

            X_new = precision * np.where(missing_mask, X_hat, obs) + (1.0 - precision) * X_hat
            objective = float(np.sum(precision * (X_new - X_hat) ** 2))
            objective_history.append(objective)

            if len(objective_history) > 1:
                delta = abs(objective_history[-1] - objective_history[-2])
                if delta < self.outer_tol:
                    X_work = X_new
                    break
            X_work = X_new

        row_weights = np.mean(precision, axis=1)
        super().fit(self._split_back(X_work), Y, sample_weights=row_weights)
        self.objective_history_ = objective_history
        self.precision_weights_ = precision
        self.imputed_X_ = X_work
        self.n_iter_ = len(objective_history)
        return self

    def _split_back(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
        for name, info in self.block_slices_.items():
            out[name] = X[:, info.start : info.end]
        return out
