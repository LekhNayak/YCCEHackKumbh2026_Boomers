"""Paired, budgeted, restartable evaluation. Model and batch selection never see dev scores."""
from __future__ import annotations

import json
from statistics import mean, stdev

import numpy as np

from ..acquisition import replay_auc
from ..challengers import Geometry, Predictor
from ..replay25 import save
from .fidelity import comparison, save_fitted, METRICS
from .policies import propose


def evaluate(model, plan, variant, floor, panel):
    keys = tuple(dict.fromkeys(("reference", variant)))
    scores = comparison(model, panel, plan.recipe, floor, keys)
    scores["selected"] = scores[variant]
    if variant != "reference":
        del scores[variant]
    return scores


def areas(curve):
    """All AUCs share the same fixed panel and exclude the zero-label-change point."""
    out = {}
    for model in curve[0]:
        out[model] = {}
        for metric in METRICS:
            vals = [row[model][metric] for row in curve]
            out[model][metric] = None if None in vals else replay_auc(vals)
    return out


def run_policy(oracle, model0, plan, variant, floor, cfg, panel, first,
               policy, seed, path, fingerprint, progress):
    g = model0.g
    record = {"policy": policy, "seed": seed, "variant": variant, "curve": [first],
              "batches": [], "diagnostics": []}
    if path.exists():
        previous = json.loads(path.read_text())
        if (any(previous[k] != record[k] for k in ("policy", "seed", "variant")) or
                previous["curve"][0] != first or
                len(previous["batches"]) + 1 != len(previous["curve"]) or
                len(previous["batches"]) != len(previous["diagnostics"])):
            raise ValueError("Incompatible saved policy or inconsistent rounds")
        record = previous
    ids, y = g.ids, g.y
    for picked in record["batches"]:
        y = np.vstack([y, oracle.query(picked)])
        ids = np.r_[ids, picked]
    if record.get("complete"):
        oracle.assert_protocol_satisfied()
        if record["area"] != areas(record["curve"]) or not path.with_suffix(".pt").exists():
            raise ValueError("Incomplete checkpoint or corrupted areas")
        return record

    def refit():
        return Predictor(Geometry(ids, y, g.cols, g.names), cfg["model_seeds"], plan.epochs)

    model = refit() if oracle.rounds_used else model0
    while oracle.rounds_used < cfg["rounds"]:
        rnd = oracle.rounds_used + 1
        progress(round=rnd, completed_rounds=rnd-1)
        idx, note = propose(policy, oracle.remaining_candidates(), model, plan, floor,
                            cfg, seed, rnd)
        y = np.vstack([y, oracle.query(idx)])
        ids = np.r_[ids, idx]
        del model
        model = refit()
        record["curve"].append(evaluate(model, plan, variant, floor, panel))
        record["batches"].append(idx.tolist())
        record["diagnostics"].append(note)
        record["audit"] = oracle.audit()
        if rnd == cfg["rounds"]:
            oracle.assert_protocol_satisfied()
            if len(np.unique(ids)) != cfg["initial"] + cfg["batch"] * cfg["rounds"]:
                raise AssertionError("Unexpected label count")
            record["area"] = areas(record["curve"])
            save_fitted(path.with_suffix(".pt"), model, plan, fingerprint, variant)
            record["complete"] = True
        save(path, record)
    return record


def delta(a, b):
    return {k: a[k]-b[k] if a[k] is not None and b[k] is not None else None for k in METRICS}


def aggregate(rows, statistic=mean):
    return {k: (statistic([r[k] for r in rows]) if all(r[k] is not None for r in rows)
                and (statistic != stdev or len(rows) > 1) else None) for k in METRICS}


def summarize_start(runs):
    """Separate acquisition gains from changes to the predictor on the same examples."""
    random = [r for r in runs.values() if r["policy"] == "random"]
    if not random or not all(r.get("complete") for r in runs.values()):
        raise ValueError("All replays, including the random baseline, must finish")
    by_method = {}
    for method in ("selected", "reference", "mean", "ridge"):
        samples = [r["area"][method] for r in random]
        base = aggregate(samples)
        by_method[method] = {
            "random_mean": base, "random_sd": aggregate(samples, stdev),
            "area": {k: r["area"][method] for k, r in runs.items()},
            "vs_random": {k: delta(r["area"][method], base)
                          for k, r in runs.items() if r["policy"] != "random"}}
    return {"methods": by_method,
            "predictor_change_on_same_batches": {
                k: delta(r["area"]["selected"], r["area"]["reference"]) for k, r in runs.items()}}


def summarize_starts(starts, cfg):
    groups = {}
    for method in ("selected", "reference"):
        values = [s["methods"][method] for s in starts]
        policies = {}
        for key in cfg["policies"]:
            diffs = [s["vs_random"][key] for s in values]
            policies[key] = {
                "mean_auc": aggregate([s["area"][key] for s in values]),
                "mean_delta": aggregate(diffs), "sd_delta": aggregate(diffs, stdev),
                "pds_wins": sum(d["pds"] > 0 for d in diffs),
                "mae_wins": sum(d["mae"] < 0 for d in diffs),
                "by_start": dict(zip(map(str, cfg["start_seeds"]), diffs))}
        groups[method] = {"random_mean": aggregate([s["random_mean"] for s in values]),
                          "policies": policies}
    return {"primary_policy": cfg["primary"], "start_seeds": cfg["start_seeds"],
            "random_seeds": cfg["random_seeds"], "methods": groups}

