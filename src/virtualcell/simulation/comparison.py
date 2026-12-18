"""Offline paired ratio sweep. Every selected trajectory pays for its own labels."""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from ..acquisition import random_acquisition, replay_auc
from ..oracle import VirtualOracle
from ..services.datasets import ROOT
from .evaluation import EvaluationPanel
from .models import LivePredictor
from .protocol import ENSEMBLES, partitions


def _score(panel, prediction, raw=None, calibrated=None):
    row = panel.score(prediction, raw, calibrated)
    row.pop("metadata")
    for key, result in row.pop("uncertainty", {}).items():
        row["rho_" + key] = result["spearman"]
    return row


def _selected_score(panel, q, predictor, fitted):
    result = _score(panel, *predictor.predict(fitted, q))
    ridge = fitted.ridge.predict(fitted.g.x[q])
    result["ridge_pds"] = _score(panel, ridge)["pds"]
    return result


def compare_split(data, config, progress, root: Path = ROOT):
    """Ratio is the only difference. All seed/weight choices precede scoring."""
    if (config.model != "phase30" or config.policy != "calibrated_hybrid"
            or config.dataset != data.cell_line or config.ensemble != "dynamic"):
        raise ValueError("Expected a Phase 3.0 calibrated Hybrid reference on the same line")
    cfg = json.loads((root/"configs/phase26.json").read_text(encoding="utf-8-sig"))
    cfg.update(config.as_dict(), compare_ensembles=ENSEMBLES)
    part = partitions(data.target_key, config, data.target_symbol)
    ids, pool, q = (part[k] for k in ("initial_idx", "candidate_idx", "eval_idx"))
    initial_y = data.delta[ids].copy()
    progress("initial_oof", 0)
    base = LivePredictor(config.model, ids, initial_y, data.target_col, data.target_symbol,
                         data.control_delta, cfg)
    predictors, weights = {}, {}
    for name in ENSEMBLES:
        model = base.with_ensemble(name)
        tag = f"{model.recipe:.2f}"
        weights[name] = tag
        # Equal numeric mixtures have exactly the same OOF errors, calibration
        # and policy inputs. Score the identical deterministic run only once.
        predictors.setdefault(tag, model)
    panel = EvaluationPanel(data, q)
    initial_fit = base.fit(ids, initial_y)
    selected = {}
    for key, predictor in predictors.items():
        initial = _selected_score(panel, q, predictor, initial_fit)
        oracle = VirtualOracle(data.delta, pool, config.batch, config.rounds)
        observed, labels, fit = ids, initial_y, initial_fit
        curve, batches = [initial], []
        for rnd in range(1, config.rounds+1):
            progress("selected_" + key, rnd)
            picked, _ = predictor.select(fit, oracle.remaining_candidates(), config.policy,
                                         cfg["acquisition_seed"], rnd)
            labels = np.vstack([labels, oracle.query(picked)])
            observed = np.r_[observed, picked]
            batches.append(picked.tolist())
            fit = predictor.fit(observed, labels)
            curve.append(_selected_score(panel, q, predictor, fit))
        oracle.assert_protocol_satisfied()
        selected[key] = {"curve": curve, "batches": batches, "audit": oracle.audit(),
                         "calibrator": predictor.calibrator}
        del fit
    del initial_fit
    random_runs = {}
    for seed in config.random_seeds:
        # Uniform queries do not depend on mixture weights. One matched draw
        # per seed. Share only these fits on exactly identical visible rows.
        oracle = VirtualOracle(data.delta, pool, config.batch, config.rounds)
        observed, labels = ids, initial_y
        curves = {key: [selected[key]["curve"][0]] for key in predictors}
        batches = []
        for rnd in range(1, config.rounds+1):
            progress(f"random_{seed}", rnd)
            rng = np.random.default_rng(np.random.SeedSequence([seed, rnd]))
            picked = random_acquisition(oracle.remaining_candidates(), config.batch, rng)
            labels = np.vstack([labels, oracle.query(picked)])
            observed = np.r_[observed, picked]
            batches.append(picked.tolist())
            fit = base.fit(observed, labels)
            neural, kernel = fit.mlp.predict(q), fit.kernel.predict(q)
            for key, predictor in predictors.items():
                w = predictor.recipe
                curves[key].append(_score(panel, w*neural + (1.-w)*kernel))
            del fit, neural, kernel
        oracle.assert_protocol_satisfied()
        random_runs[str(seed)] = {"curves": curves, "batches": batches, "audit": oracle.audit()}
    return {"config": config.as_dict(), "fingerprint": data.fingerprint,
            "initial_indices": ids.tolist(), "pool_indices": pool.tolist(),
            "evaluation_indices": q.tolist(), "weights": weights,
            "oof": {f"{w:.2f}": {"pds": row[0], "mae": -row[1]} for w, row in base._grid.items()},
            "selected": selected, "random": random_runs}


def areas(curve, metric="pds"):
    values = [r[metric] for r in curve]
    return replay_auc(values) if None not in values else None


def comparison_rows(record, cohort):
    cfg = record["config"]
    result = []
    for name in ENSEMBLES:
        key = record["weights"][name]
        curve = record["selected"][key]["curve"]
        controls = [arm["curves"][key] for arm in record["random"].values()]
        if any(len(c) != cfg["rounds"]+1 for c in [curve, *controls]):
            raise ValueError("Incomplete curve")
        random_auc = [areas(c) for c in controls]
        auc = areas(curve)
        last = curve[-1]
        result.append(dict(dataset=cfg["dataset"], cohort=cohort, seed=cfg["split_seed"],
                           ensemble=name, mlp=float(key), kernel=round(1.-float(key), 2),
                           pds_auc=auc, random_auc=mean(random_auc),
                           random_sd=stdev(random_auc) if len(random_auc)>1 else None,
                           gain=auc-mean(random_auc), ridge_auc=areas(curve, "ridge_pds"),
                           mae_auc=areas(curve, "mae"), final_pds=last["pds"],
                           final_gain=last["pds"]-mean(c[-1]["pds"] for c in controls),
                           final_mae=last["mae"], rho=last["rho_calibrated"],
                           sign_proxy=last["des_surrogate"], pearson_proxy=last["delta_pearson_degs"]))
    base = result[0]
    for r in result:
        r.update(vs_dynamic=r["pds_auc"]-base["pds_auc"],
                 gain_vs_dynamic=r["gain"]-base["gain"],
                 mae_vs_dynamic=r["mae_auc"]-base["mae_auc"])
    return result
