"""Staged hyperparameter search under a fixed budget.

Stage 1 tunes the kernel with Optuna over cached fold geometries: no model is
refitted, so several hundred trials cost less than one neural refit. Stage 2
walks a small predeclared grid for the neural family, because each point needs a
full refit on every fold. Both stages see training folds only and are scored with
the same predeclared utility used for model selection.
"""
from __future__ import annotations

import numpy as np
import optuna
from sklearn.model_selection import KFold

from ..challengers import Geometry
from ..phase27.evaluator import Evaluator
from .families import KERNEL, MLP, KernelFit, MlpFit
from .stack import _ridge

optuna.logging.set_verbosity(optuna.logging.WARNING)


def utility(row, reference):
    """Predeclared trade-off: discrimination, off-target overlap and MAE together."""
    return (row["pds_cosine"] + row["des_offtarget_proxy"]
            + (1. - row["mae"]/max(reference["mae"], 1e-8)))


def admissible(row, baselines):
    return (row["pds_cosine"] > max(b["pds_cosine"] for b in baselines)
            and row["mae"] < min(b["mae"] for b in baselines))


class FoldCache:
    """Fold-local geometries and scorers. Built once, reused by every trial."""

    def __init__(self, ids, labels, cols, names, genes, keys, null, cfg):
        folds = KFold(cfg["folds"], shuffle=True, random_state=cfg["fold_seed"])
        self.folds = []
        for fit, held in folds.split(ids):
            q = ids[held]
            g = Geometry(ids[fit], labels[fit], cols, names, max_rank=cfg["rank"])
            # keys and labels are the training subset; held indexes into it.
            ev = Evaluator(keys[held], genes, cols[q], labels[held], null)
            self.folds.append((g, q, ev))
        self.baselines = []
        for g, q, ev in self.folds:
            self.baselines.append({
                "mean": ev.proxy(np.broadcast_to(g.mean, ev.y.shape)),
                "ridge": ev.proxy(_ridge(g, q))})

    def average(self, rows):
        return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}

    def score(self, predict):
        rows = [ev.proxy(predict(g, q)) for g, q, ev in self.folds]
        return self.average(rows)

    def reference(self):
        return self.average([b["mean"] for b in self.baselines])

    def is_admissible(self, row):
        base = [self.average([b[k] for b in self.baselines]) for k in ("mean", "ridge")]
        return admissible(row, base)


def tune_kernel(cache, cfg, seed=20261218):
    space = cfg["kernel_space"]
    reference = cache.reference()
    records = []

    def objective(trial):
        p = dict(KERNEL)
        p["alpha"] = trial.suggest_float("alpha", *space["alpha"], log=True)
        p["resp"] = trial.suggest_float("resp", *space["resp"])
        p["power"] = trial.suggest_float("power", *space["power"])
        p["lin"] = trial.suggest_float("lin", *space["lin"])
        p["name_scale"] = trial.suggest_float("name_scale", *space["name_scale"])
        p["shrink"] = trial.suggest_float("shrink", *space["shrink"])
        row = cache.score(lambda g, q: KernelFit(g, p).predict(q))
        records.append({"params": p, "scores": row, "utility": utility(row, reference),
                        "admissible": cache.is_admissible(row)})
        return records[-1]["utility"]

    study = optuna.create_study(direction="maximize",
                               sampler=optuna.samplers.TPESampler(seed=seed))
    study.enqueue_trial({k: KERNEL[k] for k in
                         ("alpha", "resp", "power", "lin", "name_scale", "shrink")})
    study.optimize(objective, n_trials=cfg["kernel_trials"], gc_after_trial=True)
    # One rule everywhere: maximise the predeclared utility here, and enforce the
    # "beat Mean and Ridge" gate on the delivered predictor, not on a member.
    best = max(records, key=lambda r: r["utility"])
    return {"best": best, "n_trials": len(records), "baseline": records[0],
            "trials": sorted(records, key=lambda r: -r["utility"])[:12],
            "space": space}


def tune_mlp(cache, cfg, seed=20261218):
    """Predeclared grid. One refit per point per fold is the whole neural budget."""
    reference = cache.reference()
    records = []
    for i, override in enumerate(cfg["mlp_grid"]):
        p = dict(MLP, **override)
        row = cache.score(lambda g, q: MlpFit(g, p, seed).predict(q))
        records.append({"point": i, "params": override, "scores": row,
                        "utility": utility(row, reference),
                        "admissible": cache.is_admissible(row)})
    best = max(records, key=lambda r: r["utility"])
    return {"best": best, "grid": records}
