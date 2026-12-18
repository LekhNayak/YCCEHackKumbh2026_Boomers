"""MED-01 Phase 3.0. Cross-fitted stacking, staged tuning and a frozen checkpoint.

Stage order is fixed and every stage persists its own JSON, so an interrupted run
resumes at the first missing file. Development labels are read only after the
model, its weights, its correction and its uncertainty calibrator are frozen and
written to disk. The reserved final partition is never touched.
"""
from __future__ import annotations

import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "POLARS_MAX_THREADS"):
    os.environ.setdefault(key, "1")

import argparse
import csv
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cell_eval2
import numpy as np
import optuna
import sklearn
import torch
import xgboost

from virtualcell.challengers import Geometry, Predictor
from virtualcell.data import load_perturbation_data
from virtualcell.phase26.fidelity import variants
from virtualcell.phase27.evaluator import ControlNull, Evaluator
from virtualcell.phase30 import stack as S
from virtualcell.phase30.families import KERNEL, MLP
from virtualcell.phase30.model import Phase30Model
from virtualcell.phase30.tune import FoldCache, tune_kernel, tune_mlp
from virtualcell.replay25 import save, update
from virtualcell.splits import check_no_leakage, make_target_splits
from run_phase25 import FILES

# Frozen Phase 2.5/2.6 recipe per line, exactly as Phase 2.7 recorded it.
REFERENCE = {"K562": ("deep", "blend"), "RPE1": ("kernel", "consensus")}
PRIMARY = ("pds_cosine", "pds_l1", "mae", "des_overlap_proxy", "des_offtarget_proxy",
           "direction_at_de_proxy", "delta_pearson_degs_proxy")


def rss_mb():
    try:
        import psutil
        return round(psutil.Process().memory_info().rss / 2**20)
    except ImportError:
        return None


def manifest(d, cfg, smoke):
    h = hashlib.sha256()
    for p in sorted((ROOT / "src/virtualcell").rglob("*.py")) + [Path(__file__)]:
        h.update(p.read_bytes())
    return {"dataset": d.fingerprint, "line": d.cell_line, "config": cfg, "smoke": smoke,
            "cell_eval2": cell_eval2.__version__, "xgboost": xgboost.__version__,
            "torch": str(torch.__version__), "numpy": np.__version__,
            "sklearn": sklearn.__version__, "optuna": optuna.__version__,
            "code_sha256": h.hexdigest(),
            "access": {"train": "families, hyperparameters, stacking weights",
                       "val": "correction only", "calib": "uncertainty calibrator only",
                       "dev": "scored once after freezing", "final": "never read"},
            "panel": "dev", "final_scored": False,
            "de_source": "control z, BH 5%, abs shift", "official_wilcoxon_des": None}


def stage(folder, name, fn, force=False):
    path = folder / f"{name}.json"
    if path.exists() and not force:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    result = fn()
    save(path, result)
    return result


def archived(kind, cfg, line, d, splits, name):
    """Load a frozen comparator's development predictions and prove the rows match."""
    folder = ROOT / "outputs" / kind / cfg[kind + "_run"] / line
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8-sig"))
    prior = json.loads((folder / "partitions.json").read_text(encoding="utf-8-sig"))
    if meta["dataset"] != d.fingerprint:
        raise ValueError(f"{kind} used a different archive")
    if any(not np.array_equal(splits[k+"_idx"], prior[k]) for k in splits["partitions"]):
        raise ValueError(f"{kind} used different partitions")
    with np.load(folder / name, allow_pickle=False) as saved:
        np.testing.assert_array_equal(splits["dev_idx"], saved["indices"])
        return saved["prediction"].astype(np.float32)


def differences(a, b):
    return {k: a[k]-b[k] if a[k] is not None and b[k] is not None else None for k in PRIMARY}


def save_table(folder, table, name="ablation.csv"):
    keys = list(next(iter(table.values())))
    with (folder / name).open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["model", *keys])
        writer.writeheader()
        for model, row in table.items():
            writer.writerow(dict(row, model=model))


def smoke_config(cfg):
    cfg = json.loads(json.dumps(cfg))
    cfg.update(folds=2, rank=32, kernel_trials=3, grid_step=2,
               mlp_grid=[{"epochs": 1}, {"epochs": 1, "cosine": .4}],
               robustness_seeds=[7], kernel_feature_groups=True)
    cfg["params"]["xgboost"].update(n_estimators=4, max_depth=3)
    return cfg


def run(args, folder):
    cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
    if cell_eval2.__version__ != "0.22.0":
        raise RuntimeError("Use cell-eval2==0.22.0 for comparable bulk metric behavior")
    if args.smoke:
        cfg = smoke_config(cfg)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    clock = {}

    def progress(**kw):
        update(folder / "status.json", rss_mb=rss_mb(), **kw)

    def timed(name, fn):
        start = time.perf_counter()
        out = fn()
        clock[name] = round(time.perf_counter()-start, 2)
        return out

    progress(stage="loading")
    d = load_perturbation_data(str(args.data_dir / FILES[args.line]), args.line,
                               fixed_panel=True)
    meta = manifest(d, cfg, args.smoke)
    path = folder / "manifest.json"
    if path.exists() and json.loads(path.read_text())["code_sha256"] != meta["code_sha256"]:
        raise ValueError("Code or configuration changed. Start a fresh run ID.")
    save(path, meta)

    s = make_target_splits(d.target_key, split_seed=cfg["split_seed"])
    check_no_leakage(s)
    save(folder / "partitions.json", {k: s[k+"_idx"] for k in s["partitions"]})
    tr, val, calib, dev = s["train_idx"], s["val_idx"], s["calib_idx"], s["dev_idx"]
    for i, a in enumerate((tr, val, calib, dev)):
        for b in (tr, val, calib, dev)[i+1:]:
            if np.intersect1d(a, b).size:
                raise ValueError("Target overlap between partitions")
    cols, names, genes, keys = d.target_col, d.target_symbol, d.gene_ensg, d.target_key
    null = ControlNull(d.control_delta)
    floor = np.maximum(d.control_delta.std(0, ddof=1), 1.e-4)
    labels = d.delta[tr]
    families = tuple(cfg["families"])

    # ---------------------------------------------------------- 1 diagnosis
    def diagnosis():
        cross = timed("oof_baseline", lambda: S.oof_predictions(
            tr, labels, cols, names, cfg, floor, progress, stage="oof_baseline"))
        report = S.diagnose(cross, labels, cols, keys[tr], genes, null, families)
        gram, cross_term = S.accumulate(cross["oof"], labels,
                                        cross["extra"]["mean"], cols[tr], families)
        report["stack_normal_equations"] = {
            "families": list(families), "gram": gram.tolist(),
            "cross": cross_term.tolist(),
            "nnls": S.nnls_weights(gram, cross_term, families),
            "nnls_simplex": S.nnls_weights(gram, cross_term, families, simplex=True)}
        report["params"] = {"kernel": KERNEL, "mlp": MLP}
        del cross
        gc.collect()
        return report
    stage(folder, "diagnostics", diagnosis)

    # ------------------------------------------------------------ 2 tuning
    def tuning():
        cache = timed("fold_cache", lambda: FoldCache(tr, labels, cols, names, genes,
                                                      keys[tr], null, cfg))
        out = {"kernel": timed("tune_kernel", lambda: tune_kernel(cache, cfg)),
               "mlp": timed("tune_mlp", lambda: tune_mlp(cache, cfg)),
               "budget": {"kernel_trials": cfg["kernel_trials"],
                          "mlp_points": len(cfg["mlp_grid"]), "folds": cfg["folds"]}}
        del cache
        gc.collect()
        return out
    tuned = stage(folder, "tuning", tuning)
    params = json.loads(json.dumps(cfg["params"]))
    params["kernel"] = tuned["kernel"]["best"]["params"]
    params["mlp"] = dict(MLP, **tuned["mlp"]["best"]["params"])
    tuned_cfg = dict(cfg, params=params)

    # ---------------------------------------------------------- 3 stacking
    def stacking():
        cross = timed("oof_tuned", lambda: S.oof_predictions(
            tr, labels, cols, names, tuned_cfg, floor, progress, stage="oof_tuned"))
        gram, cross_term = S.accumulate(cross["oof"], labels,
                                        cross["extra"]["mean"], cols[tr], families)
        candidates = S.candidate_weights(gram, cross_term, families, cfg)
        scored, per_fold = S.score_candidates(cross, tr, labels, cols, genes, keys[tr],
                                              null, floor, tuned_cfg, candidates, progress)
        choice = S.choose_weights(scored, candidates)
        tuned_report = S.diagnose(cross, labels, cols, keys[tr], genes, null, families)
        del cross
        gc.collect()
        return dict(choice, candidates=candidates, per_fold=per_fold,
                    tuned_families=tuned_report["families"],
                    tuned_residual_correlation=tuned_report["residual_correlation"],
                    tuned_groups=tuned_report["groups"],
                    gram=gram.tolist(), cross=cross_term.tolist())
    chosen = stage(folder, "stacking", stacking)
    weights = {k: v for k, v in chosen["weights"].items() if v > 0}
    if not weights:
        raise ValueError("Stacking selected no family")

    # ------------------------------------------------------- 4 freeze model
    progress(stage="fitting", weights=weights)
    model = Phase30Model(dict(tuned_cfg, families=list(weights)), weights,
                         metadata={"line": args.line, "run": folder.parent.name,
                                   "stack_rule": chosen["chosen"]})
    timed("fit", lambda: model.fit(d, tr))
    val_ev = Evaluator(keys[val], genes, cols[val], d.delta[val], null)
    val_parts = model.parts(val)
    correction = S.choose_correction(
        val_parts, val_ev, weights,
        np.broadcast_to(model.g.mean, val_ev.y.shape),
        S._ridge(model.g, val), cfg)
    model.correction = correction["chosen"]
    del val_parts, val_ev
    gc.collect()

    # Uncertainty is calibrated on the partition reserved for it and nothing else.
    progress(stage="calibration")
    cal_pred, _, cal_feats = model.predict_with_uncertainty(calib)
    cal_error = np.abs(cal_pred - d.delta[calib]).mean(1)
    model.calibrator = S.fit_calibrator(cal_feats, cal_error)
    calibrated = S.apply_calibrator(model.calibrator, cal_feats)
    uncertainty = {"calib": S.uncertainty_report(
        dict(cal_feats, calibrated=calibrated), cal_pred, d.delta[calib]),
        "n_calib": int(len(calib)), "calibrator": model.calibrator}
    del cal_pred, cal_feats
    gc.collect()

    size = model.save(folder / "model.pt")
    save(folder / "locked.json", {"weights": weights, "stack_rule": chosen["chosen"],
                                 "correction": model.correction, "validation": correction,
                                 "params": params, "checkpoint_bytes": size,
                                 "n_train": len(tr), "n_val": len(val),
                                 "n_calib": len(calib), "n_dev": len(dev)})

    progress(stage="checkpoint_test")
    probe = val[:12]
    reloaded = Phase30Model.load(folder / "model.pt", d)
    np.testing.assert_allclose(reloaded.predict(probe), model.predict(probe),
                               atol=2.e-5, rtol=2.e-5)
    del reloaded
    gc.collect()

    # ------------------------------------------------- 5 development panel
    ev = Evaluator(keys[dev], genes, cols[dev], d.delta[dev], null)
    progress(stage="comparators")
    recipe, variant = REFERENCE[args.line]
    legacy = Predictor(Geometry(tr, labels, cols, names, max_rank=128),
                       [20261218, 7, 101], 12)
    legacy_preds = dict(variants(legacy, dev, recipe, floor, ["reference", variant]))
    comparators = {"phase25": legacy_preds["reference"], "phase26": legacy_preds[variant]}
    provenance = {"phase25": "Refitted frozen Phase 2.5 recipe on the same training rows"}
    for kind, file in (("phase26", "supervised_dev.npz"),
                       ("phase27", "predictions_dev.npz")):
        pred = archived(kind, cfg, args.line, d, s, file)
        if kind == "phase26":
            np.testing.assert_allclose(pred, comparators["phase26"], atol=2e-5, rtol=2e-5)
            provenance[kind] = "Archived prediction verified against the refitted recipe"
        else:
            provenance[kind] = "Archived Phase 2.7 development prediction"
        comparators[kind] = pred
    ridge_dev = S._ridge(model.g, dev)
    del legacy, legacy_preds
    gc.collect()

    parts = model.parts(dev)
    start = time.perf_counter()
    final_pred = S.combine(parts, weights, model.correction)
    clock["predict_dev"] = round(time.perf_counter()-start, 3)

    def predictions():
        # A perfect predictor, for the dispersion column and as an upper bound.
        yield "truth", ev.y
        yield "zero", np.zeros_like(ev.y)
        yield "mean", np.broadcast_to(model.g.mean, ev.y.shape)
        yield "ridge", ridge_dev
        for k, v in comparators.items():
            yield k, v
        yield "phase30", final_pred
        yield "phase30_unadjusted", S.combine(parts, weights)
        yield "phase30_equal", S.combine(parts, {k: 1./len(weights) for k in weights},
                                         model.correction)
        # Reported, never selected on: the whole PDS/MAE trade-off in one scalar.
        for gain in cfg.get("gains", S.GAINS):
            yield f"gain_{gain:.2f}", S.combine(parts, weights, f"gain_{gain:.2f}")
            if gain > 1.:
                yield (f"adaptive_{gain:.2f}",
                       S.combine(parts, weights, f"adaptive_{gain:.2f}"))
        yield "phase30_phase27_weights", S.combine(
            parts, {k: v for k, v in zip(("mlp", "kernel", "xgboost"), (.1, .8, .1))
                    if k in parts["families"]}, model.correction)
        for k in weights:
            if len(weights) > 1:
                yield "without_"+k, S.combine(parts, {j: w for j, w in weights.items()
                                                      if j != k}, model.correction)
        for k in parts["families"]:
            yield "only_"+k, parts[k]

    table, individual = {}, {}
    for method, pred in predictions():
        progress(stage="cell_eval2", model=method)
        table[method], per = ev.score(pred)
        for metric, vec in per.items():
            individual[f"{method}__{metric}"] = vec
        save(folder / "scores.json", table)
    save_table(folder, table)
    np.savez_compressed(folder / "predictions_dev.npz", prediction=final_pred,
                        indices=dev, target_key=np.asarray(keys[dev], dtype=str),
                        gene_ids=np.asarray(genes, dtype=str))
    np.savez_compressed(folder / "per_target_scores.npz", **individual, indices=dev)

    gates = {}
    for name in ("mean", "ridge", "phase25", "phase26", "phase27"):
        gates[name] = {"difference": differences(table["phase30"], table[name]),
                       "wins": {k: table["phase30"][k] < table[name][k] if k == "mae"
                                else table["phase30"][k] > table[name][k]
                                for k in PRIMARY[:5]}}
    gates["official_cell_level_gate"] = "UNVERIFIED"
    save(folder / "gates.json", gates)

    # Uncertainty on development rows, using the calibrator frozen before this point.
    _, _, dev_feats = model.predict_with_uncertainty(dev)
    uncertainty["dev"] = S.uncertainty_report(
        dict(dev_feats, calibrated=S.apply_calibrator(model.calibrator, dev_feats)),
        final_pred, ev.y)
    save(folder / "uncertainty.json", uncertainty)
    del parts, dev_feats
    gc.collect()

    # ----------------------------------------------------------- 6 seeds
    def seeds():
        rows = []
        for seed in cfg["robustness_seeds"]:
            progress(stage="seed_check", seed=seed)
            fit = Phase30Model(model.cfg, weights, model.correction).fit(d, tr, seed=seed)
            probe, _ = ev.score(fit.predict(dev))
            rows.append({"seed": seed, "phase30": probe,
                         "difference_vs_locked": differences(probe, table["phase30"])})
            del fit
            gc.collect()
        return rows
    stage(folder, "seed_checks", seeds)

    save(folder / "cost.json", {"seconds": clock, "rss_mb": rss_mb(),
                                "checkpoint_bytes": size,
                                "n_dev": len(dev), "threads": 1})
    progress(stage="completed", models=len(table))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--line", choices=FILES, required=True)
    ap.add_argument("--config", type=Path, default=ROOT/"configs/phase30.json")
    ap.add_argument("--data-dir", type=Path, default=ROOT/"data")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    folder = args.out / args.line
    folder.mkdir(parents=True, exist_ok=True)
    try:
        run(args, folder)
    except Exception as err:
        update(folder / "status.json", stage="failed", error=str(err))
        traceback.print_exc()
        sys.exit(1)
