"""Phase 2.6. Re-run the archive benchmark with paired fidelity and acquisition controls."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from virtualcell import metrics as M
from virtualcell.challengers import Geometry, Predictor
from virtualcell.data import load_perturbation_data
from virtualcell.oracle import VirtualOracle
from virtualcell.splits import make_target_splits, make_active_learning_split
from virtualcell.validation25 import fit_plan, rank_corr
from virtualcell.replay25 import Panel, save, update
from virtualcell.phase26.fidelity import (choose, comparison, restore, save_fitted,
                                         select_initial, variants)
from virtualcell.phase26.replay import (evaluate, run_policy, summarize_start,
                                       summarize_starts, delta)
from run_phase25 import FILES


def manifest(d, cfg):
    h = hashlib.sha256()
    package = ROOT / "src/virtualcell"
    for p in sorted(package.rglob("*.py")) + [Path(__file__), ROOT / "scripts/run_phase25.py"]:
        h.update(p.read_bytes())
    return {"dataset": d.fingerprint, "line": d.cell_line, "config": cfg,
            "code": h.hexdigest(), "torch": str(torch.__version__), "numpy": np.__version__,
            "acquisition": "train only, fixed dev, rounds 1 through N",
            "selection": "initial CV for replay, separate val for supervised comparison",
            "fidelity": "local DES and delta Pearson surrogates, prior mask and denominator",
            "final_scored": False}


def panel_for(d, ids):
    y = d.delta[ids]
    return Panel(ids, y, d.target_col[ids], M.significant_gene_mask(y, d.control_delta))


def verify_checkpoint(path, d, panel, model, plan, variant, floor):
    q = panel.indices[:12]
    pred = next(variants(model, q, plan.recipe, floor, [variant]))[1]
    np.testing.assert_allclose(restore(path, d, q), pred, atol=1.e-5, rtol=1.e-5)


def supervised(d, splits, plan, floor, dev, cfg, folder):
    """Only after all policies finish, fit the same full-data reference and compare."""
    tr = splits["train_idx"]
    g = Geometry(tr, d.delta[tr], d.target_col, d.target_symbol, max_rank=128)
    model = Predictor(g, cfg["model_seeds"], plan.epochs)
    val = panel_for(d, splits["val_idx"])
    choice = choose(comparison(model, val, plan.recipe, floor), cfg)
    key = choice["variant"]
    save(folder / "supervised_selection.json", choice)
    scores = evaluate(model, plan, key, floor, dev)
    preds = next(variants(model, dev.indices, plan.recipe, floor, [key]))[1]
    report = {"variant": key, "reference_recipe": plan.recipe, "epochs": plan.epochs,
              "training_rows": len(tr), "dev": scores,
              "changes": {k: delta(scores["selected"], scores[k])
                          for k in ("mean", "ridge", "reference")},
              "dispersion": M.prediction_diversity(preds)}
    np.savez_compressed(folder / "supervised_dev.npz", indices=dev.indices, prediction=preds)
    save_fitted(folder / "supervised.pt", model, plan, d.fingerprint, key, rank=128)
    verify_checkpoint(folder / "supervised.pt", d, dev, model, plan, key, floor)
    save(folder / "supervised.json", report)


def one_start(d, splits, dev, cfg, start, floor, folder):
    out = folder / f"start_{start}"
    out.mkdir(exist_ok=True)
    status = folder / "status.json"
    part = make_active_learning_split(splits, n_initial=cfg["initial"], split_seed=start)
    if not np.array_equal(part["eval_idx"], dev.indices):
        raise AssertionError("Unexpected evaluation partition")
    ids, pool = part["initial_idx"], part["candidate_idx"]
    save(out / "partition.json", part)
    update(status, stage="initial_cv", start=start)
    cols, names, y = d.target_col, d.target_symbol, d.delta[ids]
    plan = fit_plan(ids, y, cols, names, floor, cfg)
    save(out / "reference_selection.json", plan.report)
    update(status, stage="fidelity_cv", start=start)
    choice = select_initial(ids, y, cols, names, floor, d.control_delta, cfg, plan)
    save(out / "selection.json", choice)
    key = choice["variant"]
    model = Predictor(Geometry(ids, y, cols, names), cfg["model_seeds"], plan.epochs)
    save_fitted(out / "initial.pt", model, plan, d.fingerprint, key)
    cal = splits["calib_idx"]
    out_cal = model.predict(cal, plan.recipe, floor)
    corrected = next(variants(model, cal, plan.recipe, floor, [key]))[1]
    err = np.abs(corrected - d.delta[cal]).mean(1)
    save(out / "calibration.json", {
        "n": len(cal), "reference_uncertainty_vs_selected_mae": {
            "raw_rho": rank_corr(out_cal.risk[:, 0], err),
            "estimated_error_rho": rank_corr(plan.expected_mae(out_cal.risk), err),
            "model_gap_rho": rank_corr(out_cal.risk[:, 4], err)}})
    del out_cal, corrected
    first = evaluate(model, plan, key, floor, dev)
    save(out / "initial_metrics.json", first)
    verify_checkpoint(out / "initial.pt", d, dev, model, plan, key, floor)
    # Each policy uses identical start rows, model seeds, hyperparameters and epoch budget.
    # Run the predeclared challenger early. Neither ordering nor previous scores enter selection.
    jobs = [("random", s) for s in cfg["random_seeds"]]
    jobs[1:1] = [(p, cfg["acquisition_seed"]) for p in cfg["policies"]]
    runs = {}
    for i, (policy, seed) in enumerate(jobs):
        name = f"random_{seed}" if policy == "random" else policy

        def progress(**state):
            update(status, stage="replay", start=start, policy=name,
                   policy_number=i+1, policy_count=len(jobs), **state)

        oracle = VirtualOracle(d.delta, pool, cfg["batch"], cfg["rounds"])
        runs[name] = run_policy(oracle, model, plan, key, floor, cfg, dev, first,
                                policy, seed, out / f"{name}.json", d.fingerprint, progress)
        gc.collect()
    summary = summarize_start(runs)
    save(out / "summary.json", summary)
    return plan, summary


def run(args, folder):
    cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
    if args.smoke:
        cfg.update(rounds=2, folds=2, epochs=[2], random_seeds=[0, 1],
                   start_seeds=cfg["start_seeds"][:1])
    for k in ("random_seeds", "start_seeds", "policies"):
        if not cfg[k] or len(set(cfg[k])) != len(cfg[k]):
            raise ValueError(f"Missing or duplicate settings in {k}")
    if cfg["primary"] not in cfg["policies"] or "random" in cfg["policies"]:
        raise ValueError("Invalid policy configuration")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    update(folder / "status.json", stage="loading")
    d = load_perturbation_data(str(args.data_dir / FILES[args.line]), args.line, fixed_panel=True)
    meta = manifest(d, cfg)
    path = folder / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != meta:
        raise ValueError("Data, configuration or code changed. Use a fresh run directory.")
    save(path, meta)
    splits = make_target_splits(d.target_key, split_seed=cfg["split_seed"])
    save(folder / "partitions.json", {k: splits[k+"_idx"] for k in splits["partitions"]})
    dev = panel_for(d, splits["dev_idx"])
    floor = np.maximum(d.control_delta.std(0, ddof=1), 1.e-4)
    summaries = []
    for i, start in enumerate(cfg["start_seeds"]):
        plan, summary = one_start(d, splits, dev, cfg, start, floor, folder)
        if i == 0:
            first_plan = plan
        summaries.append(summary)
    save(folder / "summary.json", summarize_starts(summaries, cfg))
    update(folder / "status.json", stage="supervised_comparison")
    supervised(d, splits, first_plan, floor, dev, cfg, folder)
    update(folder / "status.json", stage="completed", starts=len(summaries))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--line", choices=FILES, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/phase26.json")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    folder = args.out / args.line
    folder.mkdir(parents=True, exist_ok=True)
    try:
        run(args, folder)
    except Exception as e:
        update(folder / "status.json", stage="failed", error=str(e))
        traceback.print_exc()
        sys.exit(1)

