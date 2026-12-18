"""Model selection within the original seed labels and independent diagnostics."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import metrics as M
from .baselines import RidgeLinearBaseline
from .challengers import (Geometry, Predictor, RECIPES, RISK_FEATURES, grouped_holdout,
                          train_member, deep_coefficients, reconstruct)


def score(p, y, cols):
    return {"pds": M.perturbation_discrimination_score(p, y, cols)["pds"],
            "mae": M.mae(p, y)}


def rank_corr(x, y):
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(spearmanr(x, y).statistic)


def average(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def choose(table):
    limit = min(table["mean"]["mae"], table["ridge"]["mae"])
    options = [k for k in table if k not in ("mean", "ridge")]
    ok = [k for k in options if table[k]["mae"] <= limit]
    if ok:
        best = max(ok, key=lambda k: (table[k]["pds"], -table[k]["mae"]))
    else:
        best = min(options, key=lambda k: (table[k]["mae"], -table[k]["pds"]))
    return best, {"mae_limit": limit, "passed_mae": bool(ok),
                  "passed_pds": table[best]["pds"] > max(table["mean"]["pds"],
                                                        table["ridge"]["pds"])}


@dataclass
class Plan:
    recipe: str
    epochs: int
    risk_model: object
    report: dict

    def expected_mae(self, risks):
        return np.maximum(self.risk_model.predict(risks), 0.)


def fit_plan(ids, labels, cols, names, floor, cfg):
    """The only labels in this function are the 300 start rows.
    Fit the error model from out-of-fold predictions of the selected recipe.
    """
    folds = list(KFold(cfg["folds"], shuffle=True, random_state=cfg["fold_seed"]).split(ids))
    scores, oof = {}, {}
    for train, hold in folds:
        g = Geometry(ids[train], labels[train], cols, names)
        q = ids[hold]
        for epochs in cfg["epochs"]:
            model = Predictor(g, cfg["model_seeds"], epochs)
            for key, p in model.candidates(q):
                if key in ("mean", "ridge") and epochs != cfg["epochs"][0]:
                    continue
                tag = key if key in ("mean", "ridge") else f"{key}@{epochs}"
                scores.setdefault(tag, []).append(score(p, labels[hold], cols[q]))
            # Keep small uncertainty descriptors and errors, never the response panels.
            for key in RECIPES:
                out = model.predict(q, key, floor)
                errors = np.abs(out.pred - labels[hold]).mean(1)
                oof.setdefault(f"{key}@{epochs}", []).append((out.risk, errors))
    table = {k: average(v) for k, v in scores.items()}
    tag, gate = choose(table)
    recipe, epochs = tag.split("@")
    features, error = zip(*oof[tag])
    risk_model = make_pipeline(StandardScaler(), Ridge(alpha=30.)).fit(
        np.vstack(features), np.concatenate(error))
    return Plan(recipe, int(epochs), risk_model,
                {"selection": tag, "gate": gate, "mean_cv": table, "fold_scores": scores,
                 "n_labelled": len(ids), "risk_features": RISK_FEATURES,
                 "risk_coefficients": risk_model[-1].coef_.tolist()})


def uncertainty_report(out, plan, y, cols):
    """Evaluate the locked OOF error model on a separate calibration panel."""
    errors = np.abs(out.pred - y).mean(1)
    pdserr = 1. - M.perturbation_discrimination_score(out.pred, y, cols)["per_perturbation"]
    effect = np.linalg.norm(y, axis=1)
    estimates = plan.expected_mae(out.risk)
    signals = dict(zip(RISK_FEATURES, out.risk.T))
    signals["estimated_mae"] = estimates
    bands = np.array_split(np.argsort(effect), 3)
    return {
        "correlations": {
            k: {"rho_mae": rank_corr(v, errors), "rho_pds_error": rank_corr(v, pdserr),
                "rho_effect": rank_corr(v, effect),
                "rho_mae_by_effect_tertile": [rank_corr(v[b], errors[b]) for b in bands]}
            for k, v in signals.items()},
        "mae_estimation_error": float(np.abs(estimates-errors).mean()),
        "bins": [{"n": len(b), "expected": float(estimates[b].mean()),
                  "actual": float(errors[b].mean())}
                 for b in np.array_split(np.argsort(estimates), 5)],
        "single_member": score(out.single, y, cols),
        "selected": score(out.pred, y, cols)}


def error_report(out, y, cols):
    """Slice the fixed panel scores, preserving ranks against the entire panel."""
    errors = np.abs(out.pred - y).mean(1)
    pds = M.perturbation_discrimination_score(out.pred, y, cols)["per_perturbation"]
    covered = out.risk[:, 3].astype(bool)
    groups = {"measured": cols >= 0, "missing": cols < 0,
              "symbol_overlap": covered, "unrelated_names": ~covered}
    for k, v in (("effect", np.linalg.norm(y, axis=1)), ("distance", out.risk[:, 2])):
        for i, b in enumerate(np.array_split(np.argsort(v), 3)):
            groups[f"{k}_tertile_{i+1}"] = b
    return {k: {"n": len(errors[b]), "mae": float(errors[b].mean()),
                "pds": float(pds[b].mean())}
            for k, b in groups.items() if len(errors[b])}


def stress_test(ids, y, cols, names, seed):
    fit, hold = grouped_holdout(ids, names, seed)
    row = {i: j for j, i in enumerate(ids)}
    g = Geometry(fit, y[[row[i] for i in fit]], cols, names)
    if g.coverage(hold)[1].any():
        raise AssertionError("Prefix groups overlap")
    truth = y[[row[i] for i in hold]]
    return {"n_fit": len(fit), "n_hold": len(hold),
            "mean": score(np.broadcast_to(g.mean, truth.shape), truth, cols[hold]),
            **{k: score(g.kernel_predict(hold, k), truth, cols[hold])
               for k in ("response", "name", "both")}}


def ablations(model, q, truth, cfg, plan):
    """Supervised comparisons on val. These scores never enter replay."""
    g = model.g
    scores = {k: score(p, truth, g.cols[q]) for k, p in model.candidates(q)}
    scores["zero"] = score(np.zeros_like(truth), truth, g.cols[q])
    for k in (16, 32, 64, 128):
        for stats in (True, False):
            x = g.features(k, stats)
            p = RidgeLinearBaseline().fit(x[g.ids], g.y).predict(x[q])
            scores[f"ridge_k{k}_stats{int(stats)}"] = score(p, truth, g.cols[q])
    for mode in ("response", "name"):
        scores[f"kernel_{mode}"] = score(g.kernel_predict(q, mode), truth, g.cols[q])
    for alpha in (.1, 2.):
        scores[f"kernel_alpha{alpha}"] = score(g.kernel_predict(q, alpha=alpha), truth,
                                                g.cols[q])
    for loss in (0., .15):
        one = train_member(g, cfg["model_seeds"][0], plan.epochs, cosine=loss)
        pred = reconstruct(g, deep_coefficients(g, [one], q)[0], q)
        scores[f"single_cosine{loss}"] = score(pred, truth, g.cols[q])
    trees = ExtraTreesRegressor(n_estimators=80, min_samples_leaf=4, max_features=.7,
                                n_jobs=1, random_state=cfg["fold_seed"])
    trees.fit(g.x[g.ids], g.coeff[:, :32])
    pred = reconstruct(g, trees.predict(g.x[q]).astype(np.float32), q)
    scores["extra_trees_pca"] = score(pred, truth, g.cols[q])
    return scores

