"""Scoring helpers layered on the peer project's `virtualcell.metrics`.

Every absolute number this project reports comes out of THEIR metric code, on THEIR
partitions, so a comparison against their Phase 2.6/2.7 tables is like-for-like.  What is
added here is the stratification the research report asks for:

  * `null_floor_mask`   -- which targets are measurable at all against the control noise
                           floor.  52.9% of K562 targets are not (INFERENCE_HANDOFF §5.2),
                           and a score averaged over them is mostly averaging noise.
  * `score_block`       -- PDS (cosine and L1), MAE, DES surrogate and delta-Pearson,
                           reported over all targets AND over measurable targets only.
"""
from __future__ import annotations

import numpy as np

from .compat import vmetrics


def control_floor(control_delta: np.ndarray, pct: float = 95.0) -> float:
    """L2 norm a real response has to clear to be distinguishable from a control row."""
    return float(np.percentile(np.linalg.norm(control_delta, axis=1), pct))


def null_floor_mask(true: np.ndarray, control_delta: np.ndarray, pct: float = 95.0):
    floor = control_floor(control_delta, pct)
    return np.linalg.norm(true, axis=1) > floor, floor


def score_block(pred, true, target_col, sig_mask, control_delta, label="") -> dict:
    pred = np.asarray(pred, np.float32); true = np.asarray(true, np.float32)
    out = {"label": label, "n": int(len(pred))}
    for dist in ("cosine", "l1"):
        out[f"pds_{dist}"] = vmetrics.perturbation_discrimination_score(
            pred, true, target_col, dist, exclusion="panel")["pds"]
    out["mae"] = vmetrics.mae(pred, true)
    out["des_surrogate"] = vmetrics.de_score(pred, true, sig_mask, target_col)["des_surrogate"]
    out["delta_pearson_degs"] = vmetrics.delta_pearson_degs(
        pred, true, sig_mask, target_col)["delta_pearson_degs"]
    out["dispersion"] = vmetrics.prediction_diversity(pred)["dispersion_ratio"]

    keep, floor = null_floor_mask(true, control_delta)
    out["measurable_n"] = int(keep.sum())
    out["measurable_frac"] = round(float(keep.mean()), 4)
    out["control_floor_l2"] = round(floor, 5)
    if keep.sum() >= 10:
        sub = vmetrics.perturbation_discrimination_score(
            pred[keep], true[keep], target_col[keep], "l1", exclusion="panel")
        out["pds_l1_measurable"] = sub["pds"]
        out["pds_cosine_measurable"] = vmetrics.perturbation_discrimination_score(
            pred[keep], true[keep], target_col[keep], "cosine", exclusion="panel")["pds"]
        out["mae_measurable"] = vmetrics.mae(pred[keep], true[keep])
    return out
