"""Frozen target-gene features for an *unseen* CRISPRi target.

Hard requirement: every feature must be computable for a target gene that never
appears as a perturbation in training.  That rules out a learned categorical ID
embedding and rules in descriptions of the gene drawn from sources other than its
own knockdown row.

Three blocks, all fitted on training rows only:

  readout_pcs   The gene's loadings on a PCA basis of the training delta matrix.
                This is the gene's position in module space *as a readout* -- it
                uses the gene's COLUMN over training perturbations, never its own
                row, so it stays available (and leakage-free) for a held-out target.
  readout_stats Summary statistics of that same column.
  baseline      Control-state descriptors from var/* (mean, std, cv, gini, clean_*):
                how abundant and how variable the gene is in unperturbed cells.

Genes with no measurement in the panel get an explicit missing-ness flag and zeroed
blocks.  Nothing is filled with a random embedding.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

READOUT_STAT_NAMES = ("col_mean", "col_std", "col_absmax", "col_q05", "col_q95")
BASELINE_NAMES = ("mean", "std", "cv", "gini", "clean_mean", "clean_std", "clean_cv")


@dataclass
class FeatureSpace:
    basis: np.ndarray            # (n_genes, k) gene PCA basis from TRAIN rows only
    mean_profile: np.ndarray     # (n_genes,) training perturbation-mean delta
    feature_names: list[str]
    mu: np.ndarray               # feature standardization, fitted on train targets
    sigma: np.ndarray
    n_components: int

    @property
    def dim(self) -> int:
        return len(self.feature_names)


def build_features(delta: np.ndarray, target_col: np.ndarray, train_idx: np.ndarray,
                   gene_stats: dict, n_components: int = 32) -> tuple[FeatureSpace, np.ndarray]:
    """Fit the feature space on `train_idx` and return (space, features for all targets)."""
    train = delta[train_idx]
    mean_profile = train.mean(axis=0).astype(np.float32)
    centered = train - mean_profile
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    k = min(n_components, vt.shape[0])
    basis = np.ascontiguousarray(vt[:k].T).astype(np.float32)   # (n_genes, k)

    names = ([f"readout_pc{i}" for i in range(k)] + list(READOUT_STAT_NAMES)
             + list(BASELINE_NAMES) + ["is_measured"])
    fs = FeatureSpace(basis=basis, mean_profile=mean_profile, feature_names=names,
                      mu=np.zeros(len(names), np.float32),
                      sigma=np.ones(len(names), np.float32), n_components=k)

    feats = _raw_features(fs, centered, target_col, gene_stats)
    fs.mu = feats[train_idx].mean(axis=0)
    fs.sigma = feats[train_idx].std(axis=0) + 1e-6
    return fs, ((feats - fs.mu) / fs.sigma).astype(np.float32)


def _raw_features(fs: FeatureSpace, centered_train: np.ndarray, target_col: np.ndarray,
                  gene_stats: dict) -> np.ndarray:
    n_t, k = len(target_col), fs.n_components
    out = np.zeros((n_t, fs.dim), dtype=np.float32)
    measured = target_col >= 0
    cols = target_col[measured]

    out[measured, :k] = fs.basis[cols]                       # readout PCs
    sub = centered_train[:, cols]                            # (n_train, n_measured)
    stats = np.stack([sub.mean(0), sub.std(0), np.abs(sub).max(0),
                      np.quantile(sub, 0.05, axis=0), np.quantile(sub, 0.95, axis=0)], axis=1)
    out[measured, k:k + len(READOUT_STAT_NAMES)] = stats

    off = k + len(READOUT_STAT_NAMES)
    for i, name in enumerate(BASELINE_NAMES):
        v = np.asarray(gene_stats[name], dtype=np.float32)[cols]
        out[measured, off + i] = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
    out[:, -1] = measured.astype(np.float32)
    return out
