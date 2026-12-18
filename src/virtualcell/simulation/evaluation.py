"""Stage 2 scoring on a copied, held-out perturbation panel."""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from .. import metrics as M
from ..acquisition import replay_auc
from ..phase26.fidelity import measure as _measure


def _get(data, key):
    return data[key] if isinstance(data, dict) else getattr(data, key)


def _json(x):
    if isinstance(x, dict): return {str(k): _json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [_json(v) for v in x]
    if isinstance(x, np.ndarray): return _json(x.tolist())
    if isinstance(x, (np.integer,)): return int(x)
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, (np.bool_,)): return bool(x)
    return x


class EvaluationPanel:
    """Own only held-out labels, target columns, and derived DEG mask."""
    def __init__(self, data, ids):
        ids = np.asarray(ids, dtype=int).copy()
        self.ids = ids
        labels = np.asarray(_get(data, "delta"))[ids].copy()
        cols = np.asarray(_get(data, "target_col"))[ids].copy()
        controls = np.asarray(_get(data, "control_delta"))
        self.labels, self.cols = labels, cols
        self.mask = M.significant_gene_mask(labels, controls).copy()
        self.metadata = {"label_status": "held_out", "domain_status": "in_domain_or_ood_unverified",
                         "pds": "cell-eval2-compatible cosine PDS", "des_surrogate": "Phase 2.6 sign agreement proxy",
                         "delta_pearson_degs": "pseudobulk control-null proxy"}

    def score(self, pred, raw=None, calibrated=None):
        pred = np.asarray(pred)
        if pred.shape != self.labels.shape: raise ValueError("pred must match held-out labels shape")
        if not np.isfinite(pred).all(): raise ValueError("pred must be finite")
        result = _measure(pred, self)
        out = {**result, "metadata": self.metadata.copy()}
        if raw is not None or calibrated is not None:
            actual = np.abs(pred-self.labels).mean(axis=1)
            out["uncertainty"] = {}
            for name, values in (("raw", raw), ("calibrated", calibrated)):
                if values is None: continue
                u = np.asarray(values, dtype=float).reshape(-1)
                if len(u) != len(actual): raise ValueError(f"{name} uncertainty must have one value per row")
                valid = np.isfinite(u) & np.isfinite(actual)
                uv, av = u[valid], actual[valid]
                sr = (spearmanr(uv, av) if valid.sum() >= 2 and np.unique(uv).size > 1 and np.unique(av).size > 1 else None)
                bins = []
                if valid.any():
                    edges = np.unique(np.quantile(u[valid], np.linspace(0, 1, 11)))
                    bi = np.searchsorted(edges[1:-1], u[valid], side="right")
                    for b in np.unique(bi):
                        sel = bi == b
                        bins.append({"n": int(sel.sum()), "mean_uncertainty": float(u[valid][sel].mean()),
                                     "mean_actual_mae": float(actual[valid][sel].mean()),
                                     # raw is a spread, not an MAE: only its ranking is meaningful
                                     "quantile_error": float(actual[valid][sel].mean()-u[valid][sel].mean()) if name == "calibrated" else None})
                out["uncertainty"][name] = {"spearman": None if sr is None or not np.isfinite(sr.statistic) else float(sr.statistic),
                    "calibration_bins": bins, "scatter": [{"index": int(i), "uncertainty": float(a), "actual_mae": float(b)}
                                for i, a, b in zip(self.ids[valid], uv, av)]}
        return _json(out)


def summarize(curves):
    """Compare score curves by metric; round zero is excluded from verified ALC-AUC."""
    if "selected" not in curves: raise ValueError("curves requires selected")
    lengths = [len(v) for v in curves.values() if v]
    if not lengths or len(lengths) != len(curves) or len(set(lengths)) != 1 or lengths[0] > 11:
        raise ValueError("All arms must have one aligned score per round, including round zero")
    n = lengths[0]
    keys = [k for k,v in curves.items() if len(v) >= n and n]
    random_keys = [k for k in keys if k.startswith("random:")]
    complete = n >= 11
    def get(row, metric):
        return row.get(metric) if isinstance(row, dict) else (row if metric == "pds" else None)
    metric_names = ("pds", "mae", "des_surrogate", "delta_pearson_degs")
    results = {}
    for metric in metric_names:
        vals = {k: [get(row, metric) for row in curves[k][:n]] for k in keys}
        vals = {k:v for k,v in vals.items() if all(x is not None and np.isfinite(x) for x in v)}
        if not vals: continue
        rnd = [vals[k] for k in random_keys if k in vals]
        auc = {k: replay_auc(v) for k,v in vals.items() if n >= 2}
        random_aucs = [auc[k] for k in random_keys if k in auc]
        random_auc_mean = float(np.mean(random_aucs)) if random_aucs else None
        random_auc_sd = float(np.std(random_aucs, ddof=1)) if len(random_aucs)>1 else None
        mean_curve = np.mean(rnd, axis=0).tolist() if rnd else []
        sd_curve = np.std(rnd, axis=0, ddof=1).tolist() if len(rnd)>1 else ([None]*n if rnd else [])
        item = {"curves": vals, "random_mean_curve": mean_curve, "random_sd_curve": sd_curve,
                "alc_auc": auc, "random_auc_mean": random_auc_mean, "random_auc_sd": random_auc_sd}
        if metric == "pds" and random_auc_mean is not None:
            gain = auc["selected"]-random_auc_mean
            item.update(pds_gain_auc_absolute=gain,
                        pds_gain_auc_relative=gain/abs(random_auc_mean) if random_auc_mean else None)
        if complete:
            item["final"] = {k:v[-1] for k,v in vals.items()}
            item["average_rounds_1_10"] = {k:float(np.mean(v[1:11])) for k,v in vals.items()}
        results[metric] = item
    pds = results.get("pds", {})
    return _json({"n_rounds": max(n-1,0), "complete": complete, "metrics": results,
                  "selected": pds.get("curves",{}).get("selected",[]),
                  "random_mean_curve": pds.get("random_mean_curve",[]),
                  "random_sd_curve": pds.get("random_sd_curve",[]),
                  "alc_auc": pds.get("alc_auc",{}), "random_auc_mean": pds.get("random_auc_mean"),
                  "random_auc_sd": pds.get("random_auc_sd"),
                  "pds_gain_auc_absolute": pds.get("pds_gain_auc_absolute"),
                  "pds_gain_auc_relative": pds.get("pds_gain_auc_relative"),
                  **({"final": pds["final"], "average_rounds_1_10": pds["average_rounds_1_10"]} if complete and pds else {})})
