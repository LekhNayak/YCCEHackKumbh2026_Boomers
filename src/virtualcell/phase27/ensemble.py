"""Heterogeneous predictor and fold-local weight estimation for Stage 1."""
from __future__ import annotations

from pathlib import Path
import os

import numpy as np
from sklearn.model_selection import KFold
import torch
from xgboost import XGBRegressor

from ..challengers import (Geometry, Predictor, Residual, deep_coefficients, reconstruct)
from ..phase26.fidelity import readout_prior
from .evaluator import Evaluator

FAMILIES = ("mlp", "kernel", "xgboost")


def simplex(values):
    weights = np.asarray(values, np.float64)
    if weights.shape != (3,) or np.any(weights < 0) or not np.isfinite(weights).all() or not weights.sum():
        raise ValueError("Expected three nonnegative finite weights with a positive sum")
    return (weights / weights.sum()).tolist()


def combine(parts, weights, correction="raw"):
    a, b, c = simplex(weights)
    pred = a*parts["mlp"] + b*parts["kernel"] + c*parts["xgboost"]
    if correction == "consensus":
        # Restrict the correction to disagreement among included families.
        active = [parts[k] for k,w in zip(FAMILIES, weights) if w > 0]
        agree = np.ones_like(pred, dtype=bool)
        for x in active[1:]:
            agree &= np.signbit(active[0]) == np.signbit(x)
        amount = .35 * (~agree) / (1.+np.abs(pred)/parts["floor"])
        pred += (amount*(parts["tail"]-pred)).astype(np.float32)
    elif correction == "light_tail":
        pred = .96*pred + .04*parts["tail"]
    elif correction != "raw":
        raise ValueError(f"Unknown correction {correction}")
    cols = parts["cols"]
    ok = cols >= 0
    pred[ok, cols[ok]] = parts["dip"]
    return pred.astype(np.float32, copy=False)


class Heterogeneous:
    """Fit on a compact observed-label matrix. No full label archive is stored."""
    def __init__(self, ids, labels, cols, names, cfg, tree_seed=None):
        g = self.g = Geometry(ids, labels, cols, names, max_rank=cfg["rank"])
        self.neural = Predictor(g, cfg["model_seeds"], cfg["epochs"])
        y = g.coeff[:, :32]
        self.scale = np.maximum(y.std(0), .01)
        self.tree = XGBRegressor(
            tree_method="hist", multi_strategy="multi_output_tree", device="cpu",
            objective="reg:squarederror", n_jobs=1,
            random_state=cfg["tree_seed"] if tree_seed is None else tree_seed, **cfg["xgb"])
        self.tree.fit(g.x[ids], y/self.scale)

    def components(self, q, floor):
        g = self.g
        if np.intersect1d(g.ids, q).size:
            raise ValueError("Predictions must be for unseen targets")
        coeff = deep_coefficients(g, self.neural.members, q)
        tree = self.tree.predict(g.x[q]).reshape(len(q), -1)
        return {"mlp": reconstruct(g, coeff.mean(0), q),
                "kernel": g.kernel_predict(q),
                "xgboost": reconstruct(g, tree*self.scale, q),
                "tail": readout_prior(g, floor)[0],
                "floor": floor, "cols": g.cols[q], "dip": g.dip}

    def ridge(self, q):
        return self.neural.ridge.predict(self.g.x[q])

    def save(self, path, fingerprint, cfg, weights, correction):
        # Store exact basis and frozen feature matrices, including PCA orientation.
        g = self.g
        state = {"schema": 1, "fingerprint": fingerprint, "ids": g.ids.tolist(),
                 "weights": weights, "correction": correction, "rank": cfg["rank"],
                 "basis": torch.from_numpy(g.basis[:32].copy()),
                 "features": torch.from_numpy(g.x), "scale": torch.from_numpy(self.scale),
                 "neural": [m.state_dict() for m in self.neural.members],
                 "xgb": bytes(self.tree.get_booster().save_raw(raw_format="ubj"))}
        tmp = Path(path).with_suffix(".part")
        torch.save(state, tmp)
        os.replace(tmp, path)


def load_fitted(path, data, *, expected_ids=None):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["schema"] != 1 or state["fingerprint"] != data.fingerprint:
        raise ValueError("Mismatched archive or checkpoint")
    ids = np.array(state["ids"], dtype=int)
    if expected_ids is not None and not np.array_equal(expected_ids, ids):
        raise ValueError("Unexpected training rows in Phase 2.7 checkpoint")
    obj = Heterogeneous.__new__(Heterogeneous)
    g = obj.g = Geometry(ids, data.delta[ids], data.target_col, data.target_symbol, state["rank"])
    g.basis, g.x = state["basis"].numpy(), state["features"].numpy()
    g.coeff = (g.y - g.mean) @ g.basis.T
    obj.neural = Predictor.__new__(Predictor)
    obj.neural.g, obj.neural.members = g, []
    for weights in state["neural"]:
        m = Residual(g.x.shape[1], len(g.basis))
        m.load_state_dict(weights)
        obj.neural.members.append(m.eval())
    obj.scale = state["scale"].numpy()
    obj.tree = XGBRegressor(n_jobs=1, device="cpu")
    obj.tree.load_model(bytearray(state["xgb"]))
    floor = np.maximum(data.control_delta.std(0, ddof=1), 1.e-4)
    return obj, state, floor


def restore_prediction(path, data, q):
    obj, state, floor = load_fitted(path, data)
    return combine(obj.components(q, floor), state["weights"], state["correction"])


def average(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def pick(scores):
    """Predeclared local rule. Never infer the organizers' hidden composite."""
    ref = [scores["mean"], scores["ridge"]]
    def admissible(r):
        return (r["pds_cosine"] > max(v["pds_cosine"] for v in ref)
                and r["mae"] < min(v["mae"] for v in ref))
    names = [k for k in scores if k not in ("mean", "ridge")]
    valid = [k for k in names if admissible(scores[k])]
    # Comparable bounded metrics, with MAE expressed as reduction relative to Mean.
    def utility(k):
        r = scores[k]
        return (r["pds_cosine"] + r["des_offtarget_proxy"]
                + (1.-r["mae"]/max(scores["mean"]["mae"], 1.e-8)))
    return max(valid or names, key=utility), bool(valid)


def fit_mixture(ids, labels, cols, names, genes, keys, null, floor, cfg, progress):
    """Training-only out-of-fold predictions. Refit every feature map inside every fold."""
    grid = {f"w{i}": simplex(row) for i, row in enumerate(cfg["blend_grid"])}
    if any(min(w) <= 0 for w in grid.values()):
        raise ValueError("Every full model must contain all three families")
    scores = {k: [] for k in ["mean", "ridge", *grid]}
    folds = KFold(cfg["folds"], shuffle=True, random_state=cfg["fold_seed"])
    for n, (fit, held) in enumerate(folds.split(ids)):
        progress(stage="train_oof", fold=n+1)
        q = ids[held]
        model = Heterogeneous(ids[fit], labels[fit], cols, names, cfg)
        ev = Evaluator(keys[q], genes, cols[q], labels[held], null)
        parts = model.components(q, floor)
        scores["mean"].append(ev.proxy(np.broadcast_to(model.g.mean, ev.y.shape)))
        scores["ridge"].append(ev.proxy(model.ridge(q)))
        for k, weights in grid.items():
            scores[k].append(ev.proxy(combine(parts, weights)))
        del model, parts
    averaged = {k: average(v) for k, v in scores.items()}
    tag, passed = pick(averaged)
    return {"weights": grid[tag], "families": FAMILIES, "chosen": tag,
            "passed_filter": passed, "grid": grid, "averages": averaged, "folds": scores}


def validation_correction(model, val, weights, floor, cfg):
    parts = model.components(val.indices, floor)
    ev = val.evaluator
    scores = {k: ev.proxy(combine(parts, weights, k)) for k in cfg["calibrations"]}
    scores["mean"] = ev.proxy(np.broadcast_to(model.g.mean, ev.y.shape))
    scores["ridge"] = ev.proxy(model.ridge(val.indices))
    key, passed = pick(scores)
    return {"chosen": key, "scores": scores, "passed_filter": passed}


def ablations(parts, weights, correction):
    yield "heterogeneous", combine(parts, weights, correction)
    yield "unadjusted", combine(parts, weights)
    yield "equal_weights", combine(parts, [1, 1, 1], correction)
    for i,k in enumerate(FAMILIES):
        drop = list(weights)
        drop[i] = 0.
        yield "without_"+k, combine(parts, drop, correction)
    for k in FAMILIES:
        yield k, parts[k]

