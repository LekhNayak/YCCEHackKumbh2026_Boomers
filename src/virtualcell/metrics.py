"""Stage 1 metrics.

Read docs/CELL_EVAL2_COMPATIBILITY.md before trusting any number out of here.

Summary of the evaluator situation, verified against cell-eval2 v0.22.0 docs:

* PDS is reimplemented here to cell-eval2's stated formula
  ``PDS_p = 1 - rank_p / (P - 1)`` over cosine distance between effect vectors, with
  mid-ranks for ties and the target gene excluded.  Because the supplied files are
  already perturbation-minus-control effects, this is exactly the quantity
  cell-eval2 computes after its own pseudobulk-and-subtract step, so the
  reimplementation is faithful rather than a substitute.
* MAE is the plain mean absolute error on the same effect vectors.
* cell-eval2 v0.22.0 exposes **no metric called DES**.  `de_score` below is a
  clearly-labelled track-specific surrogate, not an official cell-eval2 metric.
* delta_pearson_degs needs a Wilcoxon test over single cells, which the pseudobulk
  files cannot support.  `delta_pearson_degs` below substitutes an empirical null
  built from the non-targeting replicate rows (109 in K562, 130 in RPE1) to call
  significant genes at BH-FDR <= 0.05.  Documented as a surrogate, never presented
  as the evaluator's own figure.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def _mask_target(mat: np.ndarray, target_col: np.ndarray) -> np.ndarray:
    """Zero each row's own target gene, as cell-eval2's pds_* does by default."""
    out = mat.copy()
    rows = np.arange(len(target_col))
    ok = target_col >= 0
    out[rows[ok], target_col[ok]] = 0.0
    return out


def perturbation_discrimination_score(pred: np.ndarray, true: np.ndarray,
                                      target_col: np.ndarray | None = None,
                                      distance: str = "cosine") -> dict:
    """cell-eval2 PDS. 1.0 = always ranks the right profile first, 0.5 = chance."""
    if target_col is not None:
        pred, true = _mask_target(pred, target_col), _mask_target(true, target_col)
    P = len(pred)
    if distance == "cosine":
        a = pred / (np.linalg.norm(pred, axis=1, keepdims=True) + 1e-12)
        b = true / (np.linalg.norm(true, axis=1, keepdims=True) + 1e-12)
        D = 1.0 - a @ b.T
    elif distance == "l2":
        D = np.sqrt(np.maximum(
            (pred**2).sum(1)[:, None] + (true**2).sum(1)[None, :] - 2 * pred @ true.T, 0))
    elif distance == "l1":
        D = np.stack([np.abs(true - p).sum(1) for p in pred])
    else:
        raise ValueError(f"unknown distance {distance!r}")

    self_d = np.diag(D)[:, None]
    rank = (D < self_d).sum(1) + ((D == self_d).sum(1) - 1) / 2.0
    per_pert = 1.0 - rank / max(P - 1, 1)
    return {"pds": float(per_pert.mean()), "per_perturbation": per_pert,
            "distance": distance, "n_perturbations": P}


def mae(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.abs(pred - true).mean())


def mse(pred: np.ndarray, true: np.ndarray) -> float:
    return float(((pred - true) ** 2).mean())


def significant_gene_mask(true: np.ndarray, control_delta: np.ndarray,
                          fdr: float = 0.05) -> np.ndarray:
    """Per-target significant genes at BH-FDR <= `fdr`.

    SURROGATE for cell-eval2's per-cell Wilcoxon call, which the pseudobulk files
    cannot support.  The non-targeting replicate rows give a genuine per-gene null
    for the same normalization pipeline, so a two-sided z-test against that null is
    the most defensible DEG call available from this representation.
    """
    sd = control_delta.std(axis=0, ddof=1)
    sd = np.where(sd > 1e-8, sd, np.nanmedian(sd[sd > 1e-8]) if (sd > 1e-8).any() else 1.0)
    z = (true - control_delta.mean(axis=0)) / sd
    p = 2.0 * stats.norm.sf(np.abs(z))

    order = np.argsort(p, axis=1)
    ranked = np.take_along_axis(p, order, axis=1)
    m = p.shape[1]
    thresh = (np.arange(1, m + 1) / m) * fdr
    passed = ranked <= thresh
    # BH: everything up to the largest index that passes
    kmax = np.where(passed.any(1), passed.shape[1] - np.argmax(passed[:, ::-1], axis=1), 0)
    mask = np.zeros_like(p, dtype=bool)
    for i, k in enumerate(kmax):
        if k:
            mask[i, order[i, :k]] = True
    return mask


def delta_pearson_degs(pred: np.ndarray, true: np.ndarray, sig_mask: np.ndarray,
                       target_col: np.ndarray | None = None, min_genes: int = 10) -> dict:
    """Pearson r between predicted and true effect over each target's significant genes.

    Follows cell-eval2's gating: the target gene is excluded and a perturbation with
    fewer than `min_genes` significant genes is scored NaN and left out of the mean.
    """
    mask = sig_mask.copy()
    if target_col is not None:
        rows = np.arange(len(target_col)); ok = target_col >= 0
        mask[rows[ok], target_col[ok]] = False

    rs = np.full(len(pred), np.nan)
    for i in range(len(pred)):
        g = mask[i]
        if g.sum() < min_genes:
            continue
        p, t = pred[i, g], true[i, g]
        if p.std() < 1e-12 or t.std() < 1e-12:
            rs[i] = -1.0          # constant prediction on a scoreable target
            continue
        rs[i] = float(np.corrcoef(p, t)[0, 1])
    return {"delta_pearson_degs": float(np.nanmean(rs)),
            "per_perturbation": rs,
            "n_scored": int(np.isfinite(rs).sum())}


def de_score(pred: np.ndarray, true: np.ndarray, sig_mask: np.ndarray,
             target_col: np.ndarray | None = None) -> dict:
    """TRACK-SPECIFIC surrogate for the problem statement's 'DES'.

    cell-eval2 v0.22.0 has no metric of that name, so this is defined explicitly:
    the mean, over targets, of the fraction of truly-significant genes whose
    predicted effect has the correct sign (direction agreement).  0.5 = chance.
    """
    mask = sig_mask.copy()
    if target_col is not None:
        rows = np.arange(len(target_col)); ok = target_col >= 0
        mask[rows[ok], target_col[ok]] = False
    vals = np.full(len(pred), np.nan)
    for i in range(len(pred)):
        g = mask[i]
        if g.sum() < 10:
            continue
        vals[i] = float((np.sign(pred[i, g]) == np.sign(true[i, g])).mean())
    return {"des_surrogate": float(np.nanmean(vals)), "per_perturbation": vals,
            "n_scored": int(np.isfinite(vals).sum())}


def prediction_diversity(pred: np.ndarray) -> dict:
    """Collapse check: a model that outputs one vector for every target fails Stage 1."""
    mean_vec = pred.mean(axis=0)
    norms = np.linalg.norm(pred - mean_vec, axis=1)
    a = pred / (np.linalg.norm(pred, axis=1, keepdims=True) + 1e-12)
    cos = a @ a.T
    off = cos[~np.eye(len(pred), dtype=bool)]
    return {
        "mean_distance_from_centroid": float(norms.mean()),
        "centroid_norm": float(np.linalg.norm(mean_vec)),
        "dispersion_ratio": float(norms.mean() / (np.linalg.norm(mean_vec) + 1e-12)),
        "mean_pairwise_cosine": float(off.mean()),
    }


def evaluate(pred: np.ndarray, true: np.ndarray, target_col: np.ndarray,
             sig_mask: np.ndarray) -> dict:
    out = {
        "pds_cosine": perturbation_discrimination_score(pred, true, target_col, "cosine")["pds"],
        "pds_l2": perturbation_discrimination_score(pred, true, target_col, "l2")["pds"],
        "mae": mae(pred, true),
        "mse": mse(pred, true),
    }
    out["delta_pearson_degs"] = delta_pearson_degs(pred, true, sig_mask, target_col)["delta_pearson_degs"]
    out["des_surrogate"] = de_score(pred, true, sig_mask, target_col)["des_surrogate"]
    out.update(prediction_diversity(pred))
    return out
