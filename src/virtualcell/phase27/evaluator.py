"""Use native cell-eval2 bulk metrics. Differential calls are an explicit approximation."""
from __future__ import annotations

import numpy as np
import polars as pl
from cell_eval2.de import PreparedDE
from cell_eval2.metrics.delta import mae
from cell_eval2.metrics.discrimination import discrimination_score
from cell_eval2.metrics.de import de_overlap
from scipy.special import ndtri

from .. import metrics as M


class ControlNull:
    """Two-sided Gaussian control null, per-row Benjamini-Hochberg at 5%."""
    def __init__(self, controls):
        self.center = controls.mean(0)
        sd = controls.std(0, ddof=1)
        self.sd = np.where(sd > 1e-8, sd, np.median(sd[sd > 1e-8]) if (sd > 1e-8).any() else 1.)
        n = controls.shape[1]
        self.thresholds = -ndtri(.025 * np.arange(1, n+1) / n)

    def mask(self, y):
        # Invert the normal survival function once. Sort z scores instead of p-values.
        z = np.abs((y-self.center) / self.sd)
        ordered = np.sort(z, axis=1)[:, ::-1]
        passes = ordered >= self.thresholds
        last = z.shape[1]-1 - passes[:, ::-1].argmax(1)
        cutoff = np.where(passes.any(1), ordered[np.arange(len(y)), last], np.inf)
        return z >= cutoff[:, None]


def ranked(matrix, mask, cols=None):
    """Rank only significant columns by absolute shift. Column order breaks ties."""
    result = []
    for i, row in enumerate(matrix):
        ids = np.flatnonzero(mask[i])
        if cols is not None:
            ids = ids[ids != cols[i]]
        result.append(ids[np.argsort(-np.abs(row[ids]), kind="stable")])
    return result


def overlap_array(real, pred):
    if len(real) != len(pred):
        raise ValueError("Mismatched target counts")
    return np.asarray([len(np.intersect1d(a, b[:len(a)], assume_unique=True))/len(a)
                       if len(a) else 0. for a, b in zip(real, pred)])


def rank_frame(keys, order):
    width = max(map(len, order), default=0)
    if not width:
        return pl.DataFrame()
    return pl.DataFrame({str(k): pl.Series(str(k), ids, dtype=pl.Int32)
                         .extend_constant(None, width-len(ids)) for k, ids in zip(keys, order)})


def native_overlap(keys, real, pred):
    # PreparedDE accepts already ranked significant sets. No invented LFCs or p-values.
    prepared = PreparedDE(real_rank=rank_frame(keys, real), pred_rank=rank_frame(keys, pred),
                          perturbations=list(keys), sort_by="abs_pseudobulk_shift",
                          p_adj_threshold=.05, real_df=pl.DataFrame(), pred_df=pl.DataFrame())
    scores = de_overlap(prepared, k=None, metric="overlap")
    result = np.array([scores[k] for k in keys])
    np.testing.assert_allclose(result, overlap_array(real, pred), atol=1.e-12)
    return result


def bulk_scores(keys, genes, cols, y, pred, include_l1=True):
    """Use the zero origin of the signed shift scale, without subtracting control twice."""
    if (y.shape != pred.shape or len(keys) != len(y) or len(set(keys)) != len(keys)
            or y.shape[1] != len(genes) or len(set(genes)) != len(genes)
            or not np.isfinite(pred).all() or not np.isfinite(y).all()):
        raise ValueError("Invalid bulk alignment, identities or predictions")
    control = "non-targeting"
    if control in keys:
        raise ValueError("Control found among target rows")
    mapping = {str(k): str(genes[j]) if j >= 0 else None for k, j in zip(keys, cols)}
    labels = np.asarray([control, *keys], dtype=str)
    origin = np.zeros((1, y.shape[1]), np.float32)
    bulk = dict(real_bulk=(labels, np.vstack([origin, y])),
                pred_bulk=(labels, np.vstack([origin, pred])), control=control)

    def vector(vals):
        return np.array([vals[str(k)] for k in keys])
    result = {"mae": vector(mae(**bulk))}
    for dist in (("cosine", "l1") if include_l1 else ("cosine",)):
        result["pds_"+dist] = vector(discrimination_score(
            **bulk, genes=np.asarray(genes, dtype=str), target_gene_map=mapping,
            control_source="real", distance=dist, rank_denominator="n-1",
            tie_policy="midrank", exclude_target_gene=True, exclusion_scope="panel"))
    return result


class Evaluator:
    def __init__(self, keys, genes, cols, y, null):
        self.keys = list(map(str, keys))
        self.genes, self.cols, self.y, self.null = genes, cols, y, null
        self.mask = null.mask(y)
        self.real = ranked(y, self.mask)
        self.off = ranked(y, self.mask, cols)

    def proxy(self, pred):
        mask = self.null.mask(pred)
        return {"pds_cosine": M.perturbation_discrimination_score(
                    pred, self.y, self.cols, exclusion="panel")["pds"],
                "mae": M.mae(pred, self.y),
                "des_offtarget_proxy": float(overlap_array(
                    self.off, ranked(pred, mask, self.cols)).mean())}

    def score(self, pred):
        mask = self.null.mask(pred)
        order = ranked(pred, mask)
        off = ranked(pred, mask, self.cols)
        per = bulk_scores(self.keys, self.genes, self.cols, self.y, pred)
        per["des_overlap_proxy"] = native_overlap(self.keys, self.real, order)
        per["des_offtarget_proxy"] = native_overlap(self.keys, self.off, off)
        if any(len(x) >= 10 for x in self.off):
            per["direction_at_de_proxy"] = M.de_score(
                pred, self.y, self.mask, self.cols)["per_perturbation"]
            per["delta_pearson_degs_proxy"] = M.delta_pearson_degs(
                pred, self.y, self.mask, self.cols)["per_perturbation"]
        else:
            for key in ("direction_at_de_proxy", "delta_pearson_degs_proxy"):
                per[key] = np.full(len(pred), np.nan)
        avg = {k: float(np.nanmean(v)) if np.isfinite(v).any() else None for k,v in per.items()}
        avg.update(n_targets=len(self.keys), n_real_nonempty=sum(bool(len(x)) for x in self.real),
                   n_pred_nonempty=sum(bool(len(x)) for x in order),
                   n_for_direction=sum(len(x)>=10 for x in self.off),
                   mean_pred_calls=float(mask.sum(1).mean()),
                   mean_real_calls=float(self.mask.sum(1).mean()),
                   dispersion_ratio=M.prediction_diversity(pred)["dispersion_ratio"])
        return avg, per

