"""Locked retrospective replay. Only the oracle owns unrevealed pool responses."""
from __future__ import annotations

from dataclasses import dataclass
import json
from datetime import datetime, timezone
import os
import time

import numpy as np
import torch

from . import acquisition as A, metrics as M
from .challengers import Geometry, Predictor, Residual
from .validation25 import score, error_report, average, rank_corr


def save(path, record):
    def convert(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, np.generic):
            return v.item()
        raise TypeError(type(v))
    text = json.dumps(record, default=convert, allow_nan=False, indent=2)
    temp = path.with_suffix(".tmp")
    temp.write_text(text, encoding="utf-8")
    # On Windows a concurrent reader (status command, editor, scanner) can hold the
    # target open for a moment and make the rename fail. Retry before giving up.
    for attempt in range(8):
        try:
            os.replace(temp, path)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(.25)


def update(path, **record):
    record["updated"] = datetime.now(timezone.utc).isoformat()
    save(path, record)
    print(record["updated"], " ".join(f"{k}={v}" for k, v in record.items()
                                     if k != "updated"), flush=True)


def snapshot(path, model, plan, fingerprint, rank=32):
    """Save compact fitted state. Restoring reconstructs the basis from archived rows."""
    state = {"ids": model.g.ids.tolist(), "recipe": plan.recipe, "rank": rank,
             "fingerprint": fingerprint, "members": [m.state_dict() for m in model.members],
             "risk_mean": plan.risk_model[0].mean_.tolist(),
             "risk_scale": plan.risk_model[0].scale_.tolist(),
             "risk_weights": plan.risk_model[-1].coef_.tolist(),
             "risk_intercept": float(plan.risk_model[-1].intercept_)}
    tmp = path.with_suffix(".part")
    torch.save(state, tmp)
    os.replace(tmp, path)


def restore_prediction(path, data, q, floor):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["fingerprint"] != data.fingerprint:
        raise ValueError("Checkpoint belongs to a different dataset")
    ids = np.array(state["ids"], dtype=int)
    g = Geometry(ids, data.delta[ids], data.target_col, data.target_symbol, state["rank"])
    model = Predictor.__new__(Predictor)
    model.g, model.members = g, []
    for weights in state["members"]:
        member = Residual(g.x.shape[1], min(32, g.coeff.shape[1]))
        member.load_state_dict(weights)
        model.members.append(member.eval())
    out = model.predict(q, state["recipe"], floor)
    z = (out.risk - state["risk_mean"]) / state["risk_scale"]
    mae = z @ state["risk_weights"] + state["risk_intercept"]
    return out.pred, np.maximum(mae, 0.)


@dataclass
class Panel:
    indices: np.ndarray
    labels: np.ndarray
    cols: np.ndarray
    mask: np.ndarray

    def evaluate(self, model, plan, floor, detail=False):
        q = self.indices
        out = model.predict(q, plan.recipe, floor)
        row = {"selected": score(out.pred, self.labels, self.cols),
               "ridge": score(model.ridge.predict(model.g.x[q]), self.labels, self.cols),
               "mean": score(np.broadcast_to(model.g.mean, out.pred.shape),
                             self.labels, self.cols)}
        if detail:
            row["details"] = M.evaluate(out.pred, self.labels, self.cols, self.mask)
            row["slices"] = error_report(out, self.labels, self.cols)
            err = np.abs(out.pred - self.labels).mean(1)
            row["dev_rho_mae"] = {"raw": rank_corr(out.risk[:, 0], err),
                                  "calibrated": rank_corr(plan.expected_mae(out.risk), err)}
        return row


def acquire(policy, rng, candidates, model, plan, floor, batch):
    """This boundary has no eval labels, oracle or outcomes for the current pool."""
    g = model.g
    if policy == "random":
        return A.select_batch("random", candidates, None, None, g.ids, batch, rng=rng)
    out = model.predict(candidates, plan.recipe, floor)
    raw = out.risk[:, 0]
    calibrated = policy in {"calibrated", "calibrated_combined"}
    rule = {"calibrated": "uncertainty", "calibrated_combined": "combined"}.get(policy, policy)
    return A.select_batch(rule, candidates, out.pred,
                          plan.expected_mae(out.risk) if calibrated else raw,
                          g.ids, batch, feats=g.x[candidates], labelled_feats=g.x[g.ids], rng=rng)


def replay(oracle, plan, initial_model, first, panel, floor, cfg, policy, seed,
           folder, fingerprint, progress):
    """Resume by re-querying the recorded batches in a fresh simulated oracle."""
    name = f"{policy}_{seed}" if policy == "random" else policy
    path = folder / f"{name}.json"
    record = {"policy": policy, "seed": seed, "curve": [first], "batches": []}
    if path.exists():
        record = json.loads(path.read_text())
        if (record["policy"], record["seed"]) != (policy, seed) or record["curve"][0] != first:
            raise ValueError("Resume configuration or starting metrics changed")
        if len(record["curve"]) != len(record["batches"]) + 1:
            raise ValueError("Incomplete round record")
    g = initial_model.g
    model, ids, y = initial_model, g.ids, g.y
    for picked in record["batches"]:
        y = np.vstack([y, oracle.query(picked)])
        ids = np.r_[ids, picked]
    if record.get("complete"):
        oracle.assert_protocol_satisfied()
        return record
    if len(ids) > len(g.ids):
        model = Predictor(Geometry(ids, y, g.cols, g.names), cfg["model_seeds"], plan.epochs)
    while oracle.rounds_used < cfg["rounds"]:
        rnd = oracle.rounds_used + 1
        progress(policy=name, round=rnd, completed_rounds=rnd-1)
        # The random stream is round-specific so resume does not change future picks.
        rng = np.random.default_rng(np.random.SeedSequence([seed, rnd]))
        picked = acquire(policy, rng, oracle.remaining_candidates(), model, plan, floor, cfg["batch"])
        revealed = oracle.query(picked)
        ids, y = np.r_[ids, picked], np.vstack([y, revealed])
        del model
        model = Predictor(Geometry(ids, y, g.cols, g.names), cfg["model_seeds"], plan.epochs)
        done = rnd == cfg["rounds"]
        row = panel.evaluate(model, plan, floor, detail=done)
        record["batches"].append(picked.tolist())
        record["curve"].append(row)
        record["audit"] = oracle.audit()
        if done:
            oracle.assert_protocol_satisfied()
            if len(ids) != cfg["initial"] + cfg["batch"] * cfg["rounds"]:
                raise AssertionError("Incorrect labelled count")
            record["area"] = {method: {metric: A.replay_auc(
                [point[method][metric] for point in record["curve"]]) for metric in ("pds", "mae")}
                for method in ("selected", "ridge", "mean")}
            snapshot(folder / f"{name}.pt", model, plan, fingerprint)
            record["complete"] = True
        save(path, record)
    return record


def summarise(runs):
    rows = {}
    for name, r in runs.items():
        rows[name] = {f"{model}_{metric}_auc": value for model, scores in r["area"].items()
                      for metric, value in scores.items()}
        rows[name].update({f"end_{metric}": r["curve"][-1]["selected"][metric]
                           for metric in ("pds", "mae")})
    random = [r for k, r in rows.items() if k.startswith("random_")]
    base = average(random)
    spread = {k: float(np.std([r[k] for r in random], ddof=1)) if len(random)>1 else None
              for k in base}
    diff = {k: {m: v-base[m] for m, v in r.items()} for k, r in rows.items()
            if not k.startswith("random_")}
    return {"random_mean": base, "random_sd": spread, "by_policy": rows, "vs_random": diff}

