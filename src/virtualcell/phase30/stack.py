"""Cross-fitted stacking, diagnostics and the predeclared selection rule.

Every weight in here is estimated from out-of-fold predictions over training rows
only. Validation contributes the correction and nothing else. Development and
final labels are never read by any function in this module.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import nnls
from scipy.stats import spearmanr
from sklearn.model_selection import KFold

from .. import metrics as M
from ..challengers import Geometry
from ..phase26.fidelity import readout_prior
from ..phase27.ensemble import average, pick
from ..phase27.evaluator import Evaluator
from .families import KERNEL, KernelFit, fit_family

# Deviation gain. The diagnostics show every family is under-dispersed against the
# truth, and cosine PDS is driven by how much target-specific signal sits on top of
# the shared mean profile, so this one scalar dominates the PDS/MAE trade-off.
GAINS = (0.90, 1.00, 1.10, 1.25, 1.40, 1.55, 1.70, 1.85, 2.00, 2.20)


def weight_vector(weights, families):
    return np.array([float(weights.get(k, 0.)) for k in families], dtype=np.float64)


def combine(parts, weights, correction="raw"):
    """pred = mean + sum_k w_k (P_k - mean). Convex weights reduce to a plain mixture."""
    mean, families = parts["mean"], parts["families"]
    w = weight_vector(weights, families)
    if np.any(w < 0) or not np.isfinite(w).all() or not w.sum():
        raise ValueError("Expected nonnegative finite weights with a positive sum")
    pred = np.array(mean, dtype=np.float32, copy=True)[None, :].repeat(
        len(parts["cols"]), 0)
    for name, weight in zip(families, w):
        if weight:
            pred += weight * (parts[name] - mean)
    if correction == "consensus":
        active = [parts[k] for k, weight in zip(families, w) if weight]
        agree = np.ones_like(pred, dtype=bool)
        for x in active[1:]:
            agree &= np.signbit(active[0]) == np.signbit(x)
        amount = .35 * (~agree) / (1. + np.abs(pred)/parts["floor"])
        pred += (amount*(parts["tail"]-pred)).astype(np.float32)
    elif correction == "light_tail":
        pred = .96*pred + .04*parts["tail"]
    elif correction.startswith(("gain_", "shrink_")):
        pred = mean + float(correction.split("_")[1]) * (pred - mean)
    elif correction.startswith("adaptive_"):
        # Spend the gain where an effect is predicted. Half of all targets are
        # biologically null, and amplifying those costs MAE for no discrimination.
        dev = pred - mean
        strength = np.clip(np.linalg.norm(dev, axis=1) / parts["nu"], 0., 1.)[:, None]
        pred = mean + (1. + (float(correction.split("_")[1])-1.)*strength) * dev
    elif correction != "raw":
        raise ValueError(f"Unknown correction {correction}")
    cols = parts["cols"]
    ok = cols >= 0
    pred[np.flatnonzero(ok), cols[ok]] = parts["dip"]
    return pred.astype(np.float32, copy=False)


def fit_fold(ids, labels, cols, names, cfg, seed=None):
    """One fold's geometry and the retained families, refitted from scratch."""
    g = Geometry(ids, labels, cols, names, max_rank=cfg["rank"])
    fits = {k: fit_family(k, g, cfg["params"], cfg["model_seed"] if seed is None else seed)
            for k in cfg["families"]}
    return g, fits


def fold_parts(g, fits, q, floor):
    parts = {k: fit.predict(q) for k, fit in fits.items()}
    parts.update(mean=g.mean, cols=g.cols[q], dip=g.dip, floor=floor,
                 nu=observed_scale(g), tail=readout_prior(g, floor)[0],
                 families=tuple(fits))
    return parts


def observed_scale(g):
    """Median observed response magnitude. Training labels only."""
    return float(max(np.median(np.linalg.norm(g.y - g.mean, axis=1)), 1e-8))


def nnls_weights(gram, cross, families, ridge=0., simplex=False):
    """Non-negative least squares on the accumulated out-of-fold normal equations."""
    a = gram + ridge*np.trace(gram)/len(gram)*np.eye(len(gram))
    chol = cholesky(a, lower=True)
    w, _ = nnls(chol.T, solve_triangular(chol, cross, lower=True))
    if simplex and w.sum():
        w = w / w.sum()
    return {k: float(v) for k, v in zip(families, w)}


def simplex_grid(families, step=4):
    """Coarse grid over the probability simplex, corners and faces included."""
    out, n = [], len(families)

    def walk(prefix, left, depth):
        if depth == n-1:
            out.append(prefix + [left])
            return
        for v in range(left+1):
            walk(prefix + [v], left-v, depth+1)
    walk([], step, 0)
    seen, grid = set(), []
    for row in out:
        key = tuple(row)
        if key in seen or not sum(row):
            continue
        seen.add(key)
        grid.append({k: v/step for k, v in zip(families, row)})
    return grid


def candidate_weights(gram, cross, families, cfg):
    """Every stacking rule under comparison, all estimated out-of-fold."""
    cands = {"equal": {k: 1./len(families) for k in families},
             "nnls": nnls_weights(gram, cross, families),
             "nnls_simplex": nnls_weights(gram, cross, families, simplex=True),
             "nnls_ridge": nnls_weights(gram, cross, families, ridge=cfg["stack_ridge"]),
             "phase27_fixed": dict(zip(("mlp", "kernel", "xgboost"), (.1, .8, .1)))}
    for k in families:
        cands["only_"+k] = {k: 1.}
    for i, row in enumerate(simplex_grid(families, cfg["grid_step"])):
        cands[f"grid{i}"] = row
    return cands


def group_scores(pred, y, cols, groups):
    """Per-row PDS and MAE averaged inside fixed response-magnitude groups."""
    pds = M.perturbation_discrimination_score(pred, y, cols, exclusion="panel")
    row_mae = np.abs(pred - y).mean(1)
    out = {}
    for name, sel in groups.items():
        out[name] = {"n": int(sel.sum()),
                     "pds_cosine": float(pds["per_perturbation"][sel].mean()),
                     "mae": float(row_mae[sel].mean())}
    return out


def magnitude_groups(y, mean):
    norm = np.linalg.norm(y - mean, axis=1)
    edges = np.quantile(norm, [1/3, 2/3])
    return {"low": norm <= edges[0],
            "mid": (norm > edges[0]) & (norm <= edges[1]),
            "high": norm > edges[1]}, norm


def oof_predictions(ids, labels, cols, names, cfg, floor, progress, stage="oof"):
    """Hold out every training row exactly once. Returns the assembled OOF matrices."""
    folds = KFold(cfg["folds"], shuffle=True, random_state=cfg["fold_seed"])
    families = tuple(cfg["families"])
    oof = {k: np.zeros_like(labels) for k in families}
    extra = {k: np.zeros_like(labels) for k in ("mean", "ridge", "tail")}
    recon, held_rows, dips, nus, kernel_modes = [], [], [], [], []
    for n, (fit, held) in enumerate(folds.split(ids)):
        progress(stage=stage, fold=n+1)
        q = ids[held]
        g, fits = fit_fold(ids[fit], labels[fit], cols, names, cfg)
        parts = fold_parts(g, fits, q, floor)
        for k in families:
            oof[k][held] = parts[k]
        extra["mean"][held] = g.mean
        extra["tail"][held] = parts["tail"]
        extra["ridge"][held] = _ridge(g, q)
        held_rows.append(held)
        dips.append(float(g.dip))
        nus.append(observed_scale(g))
        # Which feature group the kernel actually earns its margin from.
        if cfg.get("kernel_feature_groups"):
            p = dict(cfg["params"].get("kernel") or {})
            kernel_modes.append({
                mode: KernelFit(g, dict(p, resp=0. if mode == "name" else p.get(
                    "resp", KERNEL["resp"]),
                    name_scale=0. if mode == "response" else p.get(
                        "name_scale", KERNEL["name_scale"]))).predict(q)
                for mode in ("response", "name")})
        # How much of a held-out profile the fold's own basis can represent at all.
        centred = labels[held] - g.mean
        for rank in (32, cfg["rank"]):
            basis = g.basis[:rank]
            recon.append({"fold": n+1, "rank": int(rank), "mae": float(np.abs(
                centred - (centred @ basis.T) @ basis).mean())})
        del g, fits, parts
    return {"oof": oof, "extra": extra, "recon": recon, "held": held_rows,
            "dips": dips, "nus": nus, "kernel_modes": kernel_modes}


def oof_parts(cross, held, cols, ids, floor, families, fold):
    parts = {k: cross["oof"][k][held] for k in families}
    parts.update(mean=cross["extra"]["mean"][held][0], tail=cross["extra"]["tail"][held][0],
                 cols=cols[ids[held]], dip=cross["dips"][fold], floor=floor,
                 nu=cross["nus"][fold], families=tuple(families))
    return parts


def _ridge(g, q):
    from ..baselines import RidgeLinearBaseline
    return RidgeLinearBaseline().fit(g.x[g.ids], g.y).predict(g.x[q])


def accumulate(oof, labels, mean, cols, families):
    """Normal equations for stacking, over off-self coordinates only."""
    keep = np.ones(labels.shape[1], dtype=bool)
    keep[np.unique(cols[cols >= 0])] = False
    dev = np.stack([(oof[k] - mean)[:, keep].ravel() for k in families])
    target = (labels - mean)[:, keep].ravel()
    return dev @ dev.T, dev @ target


def diagnose(cross, labels, cols, keys, genes, null, families):
    """Error analysis on out-of-fold predictions. No development rows are involved."""
    oof, extra = cross["oof"], cross["extra"]
    mean = extra["mean"]
    groups, norm = magnitude_groups(labels, mean)
    ev = Evaluator(keys, genes, cols, labels, null)
    report = {"n_rows": int(len(labels)), "reconstruction_mae": cross["recon"],
              "truth_dispersion": float(np.linalg.norm(labels-mean, axis=1).mean()),
              "families": {}, "residual_correlation": {}, "groups": {}}
    if cross["kernel_modes"]:
        blocks = {}
        for mode in cross["kernel_modes"][0]:
            pred = np.zeros_like(labels)
            for held, block in zip(cross["held"], cross["kernel_modes"]):
                pred[held] = block[mode]
            blocks["kernel_"+mode] = pred
        for name, pred in blocks.items():
            report["families"][name] = dict(ev.proxy(pred), dispersion_ratio=float(
                np.linalg.norm(pred-mean, axis=1).mean()
                / max(np.linalg.norm(labels-mean, axis=1).mean(), 1e-9)))
    resid = {}
    for k in list(families) + ["mean", "ridge"]:
        pred = oof[k] if k in oof else extra[k]
        resid[k] = (pred - labels).ravel()
        report["families"][k] = dict(
            ev.proxy(pred),
            dispersion=float(np.linalg.norm(pred-mean, axis=1).mean()),
            dispersion_ratio=float(np.linalg.norm(pred-mean, axis=1).mean()
                                   / max(np.linalg.norm(labels-mean, axis=1).mean(), 1e-9)),
            mean_abs_deviation=float(np.abs(pred-mean).mean()))
        report["groups"][k] = group_scores(pred, labels, cols, groups)
    names = list(resid)
    for i, a in enumerate(names):
        for b in names[i+1:]:
            report["residual_correlation"][f"{a}|{b}"] = float(
                np.corrcoef(resid[a], resid[b])[0, 1])
    report["magnitude_quantiles"] = [float(x) for x in np.quantile(norm, [0, .33, .67, 1])]
    return report


def score_candidates(cross, ids, labels, cols, genes, keys, null, floor, cfg, candidates,
                     progress):
    """Score every stacking rule on the stored out-of-fold predictions."""
    families = tuple(cfg["families"])
    rows = {k: [] for k in list(candidates) + ["mean", "ridge"]}
    for fold, held in enumerate(cross["held"]):
        progress(stage="stack_scoring", fold=fold+1)
        q = ids[held]
        parts = oof_parts(cross, held, cols, ids, floor, families, fold)
        ev = Evaluator(keys[held], genes, cols[q], labels[held], null)
        rows["mean"].append(ev.proxy(np.broadcast_to(parts["mean"], ev.y.shape)))
        rows["ridge"].append(ev.proxy(cross["extra"]["ridge"][held]))
        for name, weights in candidates.items():
            if not any(weights.get(k, 0.) for k in families):
                rows[name].append(rows["mean"][-1])
                continue
            rows[name].append(ev.proxy(combine(parts, weights)))
        del parts, ev
    return {k: average(v) for k, v in rows.items()}, rows


def choose_weights(scored, candidates):
    tag, passed = pick(scored)
    return {"chosen": tag, "weights": candidates.get(tag, {}), "passed_filter": passed,
            "averages": scored}


def choose_correction(parts, ev, weights, mean_pred, ridge_pred, cfg):
    """Validation decides the correction only. The mixture is already frozen."""
    gains = cfg.get("gains", GAINS)
    options = (list(cfg["calibrations"]) + [f"gain_{g:.2f}" for g in gains]
               + [f"adaptive_{g:.2f}" for g in gains if g > 1.])
    scores = {k: ev.proxy(combine(parts, weights, k)) for k in options}
    scores["mean"] = ev.proxy(mean_pred)
    scores["ridge"] = ev.proxy(ridge_pred)
    key, passed = pick(scores)
    return {"chosen": key if key in options else "raw", "passed_filter": passed,
            "scores": scores}


# --------------------------------------------------------------- uncertainty
UNCERTAINTY = ("mlp_sd", "mc_dropout_sd", "bootstrap_sd", "family_gap", "distance",
               "magnitude", "calibrated")


def bootstrap_spread(fit, q, n=8, fraction=.8, seed=20261218):
    """Refit the kernel on row subsamples. Disagreement needs no held-out label."""
    rng = np.random.default_rng(seed)
    size = max(int(fraction*len(fit.g.ids)), 8)
    preds = []
    for _ in range(n):
        rows = rng.choice(len(fit.g.ids), size=size, replace=False)
        preds.append(type(fit)(fit.g, fit.p, rows=np.sort(rows)).predict(q))
    return np.stack(preds).std(0, ddof=1).mean(1)


def uncertainty_features(fits, parts, g, q, weights, bootstrap=8):
    """Raw disagreement signals. None of them reads a held-out label."""
    out = {}
    if "kernel" in fits and bootstrap:
        out["bootstrap_sd"] = bootstrap_spread(fits["kernel"], q, n=bootstrap)
    if "mlp" in fits:
        members = fits["mlp"].member_predictions(q)
        out["mlp_sd"] = members.std(0, ddof=1).mean(1)
        out["mc_dropout_sd"] = fits["mlp"].member_predictions(q, dropout=True).std(
            0, ddof=1).mean(1)
        del members
    active = [k for k in parts["families"] if weights.get(k, 0.)]
    stack = np.stack([parts[k] for k in active])
    out["family_gap"] = stack.std(0, ddof=1).mean(1) if len(active) > 1 else np.zeros(len(q))
    out["distance"] = g.coverage(q)[0]
    pred = combine(parts, weights)
    out["magnitude"] = np.abs(pred - g.mean).mean(1)
    return {k: np.asarray(v, dtype=np.float64) for k, v in out.items()}


def fit_calibrator(features, error):
    """Non-negative linear map from disagreement signals onto absolute error."""
    keys = sorted(features)
    x = np.column_stack([features[k] for k in keys])
    mu, sd = x.mean(0), np.maximum(x.std(0), 1e-9)
    z = np.column_stack([(x-mu)/sd, np.ones(len(x))])
    w, _ = nnls(z, error)
    return {"keys": keys, "mu": mu.tolist(), "sd": sd.tolist(), "w": w.tolist()}


def apply_calibrator(cal, features):
    x = np.column_stack([features[k] for k in cal["keys"]])
    z = np.column_stack([(x-np.asarray(cal["mu"]))/np.asarray(cal["sd"]),
                         np.ones(len(x))])
    return z @ np.asarray(cal["w"])


def uncertainty_report(features, pred, y):
    """Spearman against held-out error, and against true magnitude for comparison."""
    error = np.abs(pred - y).mean(1)
    magnitude = np.linalg.norm(y - y.mean(0), axis=1)
    out = {}
    for k, v in features.items():
        if np.allclose(v, v[0]):
            out[k] = {"rho_error": None, "rho_magnitude": None}
            continue
        out[k] = {"rho_error": float(spearmanr(v, error).statistic),
                  "rho_magnitude": float(spearmanr(v, magnitude).statistic)}
        order = np.argsort(v)
        bins = np.array_split(order, 4)
        out[k]["bins"] = [{"mean_signal": float(v[b].mean()),
                           "mean_error": float(error[b].mean())} for b in bins]
    return out
