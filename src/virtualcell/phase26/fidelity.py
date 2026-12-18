"""Fidelity-aware prediction using only observed rows and fixed control statistics."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold
import torch

from .. import metrics as M
from ..challengers import Geometry, Predictor, RECIPES, Residual
from ..replay25 import snapshot
from ..validation25 import score


VARIANTS = ("reference", "blend", "matched", "conservative", "tail", "matched_tail",
            "reliable", "kernel", "light_tail", "consensus", "partial_blend")
FIDELITY = ("des_surrogate", "delta_pearson_degs")
METRICS = ("pds", "mae", *FIDELITY)


def readout_prior(g, floor):
    """Estimate recurrent signed shifts and reliability across labelled profiles."""
    y = g.y.copy()
    own = g.cols[g.ids]
    ok = own >= 0
    y[ok, own[ok]] = g.mean[own[ok]]
    # Bounded tail weights let repeated large changes contribute more without
    # allowing one exceptionally large observation to dictate an output sign.
    z = np.minimum(np.abs(y) / floor, 5.)
    w = 1. + z*z
    tail = np.einsum("ij,ij->j", w, y) / w.sum(0)
    tail *= np.linalg.norm(g.mean) / max(float(np.linalg.norm(tail)), 1.e-8)
    var = y.var(0)
    reliability = np.clip((var - floor**2) / np.maximum(var, 1.e-8), 0., 1.)
    return tail, reliability


def variants(model, q, recipe, floor, keys=VARIANTS):
    """Return paired predictions from a single fit, holding the self term fixed."""
    if recipe not in RECIPES or not set(keys) <= set(VARIANTS):
        raise ValueError("Unknown predictor")
    g = model.g
    deep, kernel, _ = model.components(q)
    base = model.mix(deep, kernel, recipe)
    weight = np.where(g.coverage(q)[1], .8, .30).astype(np.float32)[:, None]
    matched = weight * kernel + (1.-weight) * deep
    tail, reliability = readout_prior(g, floor)
    for key in keys:
        if key == "reference":
            yield key, base
            continue
        if key == "kernel":
            pred = kernel.copy()
        elif key == "blend":
            pred = .5*(deep + kernel)
        elif key == "matched":
            pred = matched.copy()
        elif key == "conservative":
            pred = .75*base + .25*g.mean
        elif key == "tail":
            pred = .82*base + .18*tail
        elif key == "light_tail":
            pred = .96*base + .04*tail
        elif key == "partial_blend":
            pred = .8*base + .2*matched
        elif key == "consensus":
            # Only regularize conflicting, low-magnitude estimates. Preserve the
            # original prediction for coordinates supported by both estimators.
            disagreement = np.signbit(deep) != np.signbit(kernel)
            blend = .35 * disagreement.astype(np.float32) / (1. + np.abs(base)/floor)
            pred = base + blend*(tail-base)
        elif key == "matched_tail":
            pred = .82*matched + .18*tail
        elif key == "reliable":
            pred = g.mean + (.5 + .5*reliability) * (matched-g.mean)
        good = g.cols[q] >= 0
        pred[good, g.cols[q][good]] = base[good, g.cols[q][good]]
        yield key, pred


def measure(pred, panel):
    """Keep the existing two surrogate definitions, mask and eligibility cutoff."""
    y, cols, mask = panel.labels, panel.cols, panel.mask
    result = score(pred, y, cols)
    eligible = mask.sum(1)
    good = cols >= 0
    eligible[good] -= mask[good, cols[good]]
    count = int(np.sum(eligible >= 10))
    if not count:
        return dict(result, n_scored=0, des_surrogate=None, delta_pearson_degs=None)
    des = M.de_score(pred, y, mask, cols)
    rho = M.delta_pearson_degs(pred, y, mask, cols)
    if des["n_scored"] != count or rho["n_scored"] != count:
        raise AssertionError("Surrogate denominators disagree")
    return dict(result, n_scored=count, des_surrogate=des["des_surrogate"],
                delta_pearson_degs=rho["delta_pearson_degs"])


def comparison(model, panel, recipe, floor, keys=VARIANTS):
    table = {k: measure(p, panel) for k, p in variants(model, panel.indices, recipe, floor, keys)}
    table["mean"] = measure(np.broadcast_to(model.g.mean, panel.labels.shape), panel)
    table["ridge"] = measure(model.ridge.predict(model.g.x[panel.indices]), panel)
    return table


def choose(table, cfg):
    """Constrained Pareto improvement. Keep the paired reference on a tie or failure."""
    ref = table["reference"]
    pds_min = max(ref["pds"] - cfg["max_pds_drop"], table["mean"]["pds"], table["ridge"]["pds"])
    mae_max = min(ref["mae"]*(1.+cfg["max_relative_mae_increase"]),
                  table["mean"]["mae"], table["ridge"]["mae"])
    eligible = []
    if ref["n_scored"]:
        for k in VARIANTS:
            row = table[k]
            if (row["pds"] >= pds_min and row["mae"] <= mae_max and
                    all(row[m] >= ref[m] for m in FIDELITY) and
                    any(row[m] > ref[m] for m in FIDELITY)):
                eligible.append(k)

    def gain(k):
        # Both gains have range two after mapping DES onto [-1,1].
        return (2*(table[k]["des_surrogate"] - ref["des_surrogate"])
                + table[k]["delta_pearson_degs"] - ref["delta_pearson_degs"],
                table[k]["pds"])

    pick = max(eligible, key=gain) if eligible else "reference"
    return {"variant": pick, "eligible": eligible, "fallback": not eligible,
            "min_pds": pds_min, "max_mae": mae_max, "scores": table}


def select_initial(ids, labels, cols, names, floor, controls, cfg, plan):
    """Only initial labels enter the comparison. Pool and development rows are absent."""
    from ..replay25 import Panel
    folds = KFold(cfg["folds"], shuffle=True, random_state=cfg["fold_seed"])
    mask = M.significant_gene_mask(labels, controls)
    results = []
    for tr, held in folds.split(ids):
        g = Geometry(ids[tr], labels[tr], cols, names)
        model = Predictor(g, cfg["model_seeds"], plan.epochs)
        panel = Panel(ids[held], labels[held], cols[ids[held]], mask[held])
        results.append(comparison(model, panel, plan.recipe, floor))
    table = {}
    for k in results[0]:
        weights = [r[k]["n_scored"] for r in results]
        table[k] = {"n_scored": sum(weights)}
        for metric in METRICS:
            vals = [r[k][metric] for r in results]
            if metric in FIDELITY:
                table[k][metric] = (sum(w*v for w, v in zip(weights, vals) if w) /
                                    sum(weights) if sum(weights) else None)
            else:
                table[k][metric] = float(np.mean(vals))
    return dict(choose(table, cfg), folds=results, reference_recipe=plan.recipe,
                reference_epochs=plan.epochs)


def save_fitted(path, model, plan, fingerprint, variant, rank=32):
    """Versioned checkpoint. The reference risk model is kept for comparisons only."""
    tmp = Path(path).with_suffix(".writing")
    snapshot(tmp, model, plan, fingerprint, rank)
    state = torch.load(tmp, map_location="cpu", weights_only=True)
    state.update(phase="2.6", variant=variant)
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_fitted(path, d, *, expected_ids=None):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("phase") != "2.6" or state["fingerprint"] != d.fingerprint:
        raise ValueError("Wrong checkpoint version or archive")
    ids = np.asarray(state["ids"], dtype=int)
    if expected_ids is not None and not np.array_equal(expected_ids, ids):
        raise ValueError("Unexpected training rows in Phase 2.6 checkpoint")
    g = Geometry(ids, d.delta[ids], d.target_col, d.target_symbol, state["rank"])
    obj = Predictor.__new__(Predictor)
    obj.g, obj.members = g, []
    for weights in state["members"]:
        member = Residual(g.x.shape[1], min(32, g.coeff.shape[1]))
        member.load_state_dict(weights)
        obj.members.append(member.eval())
    floor = np.maximum(d.control_delta.std(0, ddof=1), 1.e-4)
    return obj, state, floor


def restore(path, d, q):
    obj, state, floor = load_fitted(path, d)
    return next(variants(obj, q, state["recipe"], floor, [state["variant"]]))[1]

