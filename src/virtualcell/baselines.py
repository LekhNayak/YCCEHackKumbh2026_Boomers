"""Mandatory Stage 1 baselines, plus one diagnostic baseline.

The diagnostic one matters: `SelfKnockdownBaseline` adds nothing but the target's own
transcript dip on top of the perturbation mean.  It isolates how much of any PDS gain
comes from the trivial own-gene fingerprint rather than from modelling the downstream
response, which is the honest way to read the neural model's score.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge


class ZeroBaseline:
    """Mandatory baseline 1 -- 'Control': no expression change anywhere."""

    name = "control_zero"

    def fit(self, *_, **__):
        return self

    def predict(self, n_targets: int, n_genes: int, **__) -> np.ndarray:
        return np.zeros((n_targets, n_genes), dtype=np.float32)


class PerturbationMeanBaseline:
    """Mandatory baseline 2 -- the average perturbed profile for every target."""

    name = "perturbation_mean"

    def fit(self, delta_train: np.ndarray):
        self.mean_ = delta_train.mean(axis=0).astype(np.float32)
        return self

    def predict(self, n_targets: int, n_genes: int, **__) -> np.ndarray:
        return np.repeat(self.mean_[None, :], n_targets, axis=0)


class RidgeLinearBaseline:
    """Mandatory baseline 3 -- multi-output ridge on the same frozen gene features."""

    name = "ridge_linear"

    def __init__(self, alpha: float = 10.0):
        self.alpha = alpha

    def fit(self, feats_train: np.ndarray, delta_train: np.ndarray):
        self.mean_ = delta_train.mean(axis=0).astype(np.float32)
        self.model_ = Ridge(alpha=self.alpha, fit_intercept=True)
        self.model_.fit(feats_train, delta_train - self.mean_)
        return self

    def predict(self, feats: np.ndarray, **__) -> np.ndarray:
        return (self.mean_ + self.model_.predict(feats)).astype(np.float32)


class SelfKnockdownBaseline:
    """Diagnostic -- perturbation mean plus a dip at the target's own transcript."""

    name = "mean_plus_self_knockdown"

    def fit(self, delta_train: np.ndarray, target_col_train: np.ndarray):
        self.mean_ = delta_train.mean(axis=0).astype(np.float32)
        ok = target_col_train >= 0
        self.dip_ = float(np.median(
            delta_train[np.arange(len(target_col_train))[ok], target_col_train[ok]]))
        return self

    def predict(self, n_targets: int, n_genes: int, target_col: np.ndarray, **__) -> np.ndarray:
        out = np.repeat(self.mean_[None, :], n_targets, axis=0).copy()
        ok = target_col >= 0
        out[np.arange(n_targets)[ok], target_col[ok]] = self.dip_
        return out
