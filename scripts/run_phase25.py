"""Run the Phase 2.5 comparisons and a corrected Phase 2 replay on a single line."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from virtualcell import metrics as M
from virtualcell.data import load_perturbation_data
from virtualcell.splits import make_target_splits, make_active_learning_split
from virtualcell.oracle import VirtualOracle
from virtualcell.challengers import Geometry, Predictor
from virtualcell.validation25 import (fit_plan, stress_test, uncertainty_report, ablations,
                                      average)
from virtualcell.replay25 import (Panel, replay, save, snapshot, update, summarise,
                                  restore_prediction)

FILES = {"K562": "K562_essential_normalized_bulk_01.h5ad",
         "RPE1": "rpe1_normalized_bulk_01.h5ad"}


def manifest(d, cfg):
    code = hashlib.sha256()
    for p in sorted((ROOT / "src/virtualcell").glob("*.py")) + [Path(__file__)]:
        code.update(p.read_bytes())
    return {"cell_line": d.cell_line, "file": d.fingerprint, "config": cfg,
            "panel_dropped": d.dropped_genes.tolist(), "code_sha256": code.hexdigest(),
            "numpy": np.__version__, "torch": str(torch.__version__),
            "training": "initial + queried train rows", "evaluation": "dev",
            "selection": "CV within initial only", "auc": "normalised trapezoid on 1..N",
            "surrogates": ["des_surrogate", "delta_pearson_degs"]}


def prior_scores(d, splits, panel):
    """Re-score compatible archived Phase 1.5 predictions, never used for tuning."""
    root = ROOT / "outputs/phase15" / d.cell_line
    files = [root / f for f in ("audit.json", "splits_v2.json", "predictions_dev.npz")]
    if not all(p.exists() for p in files):
        return {"skipped": "Phase 1.5 archive missing"}
    audit, previous = [json.loads(p.read_text(encoding="utf-8-sig")) for p in files[:2]]
    if audit["fingerprint"] != d.fingerprint or any(
            not np.array_equal(previous[k+"_idx"], splits[k+"_idx"]) for k in splits["partitions"]):
        return {"skipped": "Different data or split"}
    with np.load(files[2], allow_pickle=False) as archive:
        if not (np.array_equal(archive["true"], panel.labels) and
                np.array_equal(archive["target_col"], panel.cols)):
            return {"skipped": "Incompatible ground truth or column order"}
        return {k: M.evaluate(archive[k], panel.labels, panel.cols, panel.mask)
                for k in ("control_zero", "perturbation_mean", "ridge_linear", "gpc_pds")}


def supervised(d, splits, cfg, folder, floor, panel, plan):
    """A separate supervised comparison. Returns no data to the policy."""
    tr, val = splits["train_idx"], splits["val_idx"]
    g = Geometry(tr, d.delta[tr], d.target_col, d.target_symbol, max_rank=128)
    model = Predictor(g, cfg["model_seeds"], plan.epochs)
    table = ablations(model, val, d.delta[val], cfg, plan)
    dev = panel.evaluate(model, plan, floor, detail=True)
    snapshot(folder / "supervised.pt", model, plan, d.fingerprint, rank=128)
    predictions = model.predict(panel.indices, plan.recipe, floor)
    np.savez_compressed(folder / "supervised_dev.npz", indices=panel.indices,
                        prediction=predictions.pred, risk_features=predictions.risk,
                        estimated_mae=plan.expected_mae(predictions.risk))
    reference = prior_scores(d, splits, panel)
    changes = {k: {"delta_pds": dev["selected"]["pds"] - v["pds_cosine"],
                   "delta_mae": dev["selected"]["mae"] - v["mae"]}
               for k, v in reference.items() if isinstance(v, dict)}
    save(folder / "supervised.json", {"training_rows": len(tr), "recipe": plan.recipe,
         "epochs": plan.epochs, "validation_comparisons": table, "dev": dev,
         "phase15_dev": reference, "delta_vs_phase15": changes})


def one_start(d, splits, cfg, folder, start, panel, floor):
    out = folder / f"start_{start}"
    out.mkdir(exist_ok=True)
    status = folder / "status.json"
    al = make_active_learning_split(splits, n_initial=cfg["initial"], split_seed=start)
    initial, pool = al["initial_idx"], al["candidate_idx"]
    save(out / "partition.json", al)
    update(status, stage="initial_cv", start=start)
    cols = d.target_col
    labels = d.delta[initial]
    plan = fit_plan(initial, labels, cols, d.target_symbol, floor, cfg)
    save(out / "selection.json", plan.report)
    save(out / "grouped.json", stress_test(initial, labels, cols, d.target_symbol, cfg["fold_seed"]))
    update(status, stage="calibration", start=start, recipe=plan.recipe, epochs=plan.epochs)
    model = Predictor(Geometry(initial, labels, cols, d.target_symbol),
                      cfg["model_seeds"], plan.epochs)
    calib = splits["calib_idx"]
    out_cal = model.predict(calib, plan.recipe, floor, single=True)
    save(out / "calibration.json", uncertainty_report(out_cal, plan, d.delta[calib], cols[calib]))
    snapshot(out / "initial.pt", model, plan, d.fingerprint)
    restored, risk = restore_prediction(out / "initial.pt", d, calib[:12], floor)
    np.testing.assert_allclose(restored, out_cal.pred[:12], atol=1e-5)
    np.testing.assert_allclose(risk, plan.expected_mae(out_cal.risk[:12]), atol=1e-5)
    del out_cal
    first = panel.evaluate(model, plan, floor, detail=True)
    save(out / "initial_metrics.json", first)
    jobs = [("random", s) for s in cfg["random_seeds"]] + [(p, 0) for p in cfg["policies"]]
    runs = {}
    for i, (policy, seed) in enumerate(jobs):
        def progress(**kw):
            update(status, stage="replay", start=start, policy_number=i+1,
                   policy_count=len(jobs), **kw)
        oracle = VirtualOracle(d.delta, pool, cfg["batch"], cfg["rounds"])
        key = f"random_{seed}" if policy == "random" else policy
        runs[key] = replay(oracle, plan, model, first, panel, floor, cfg, policy, seed,
                           out, d.fingerprint, progress)
        gc.collect()
    summary = summarise(runs)
    save(out / "summary.json", summary)
    return plan, summary


def run(args, folder):
    cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
    if args.smoke:
        cfg.update(rounds=2, epochs=[2], folds=2, random_seeds=[0, 1],
                   start_seeds=cfg["start_seeds"][:1])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    update(folder / "status.json", stage="loading")
    d = load_perturbation_data(str(args.data_dir / FILES[args.line]), args.line, fixed_panel=True)
    record = manifest(d, cfg)
    file = folder / "manifest.json"
    if file.exists() and record != json.loads(file.read_text()):
        raise ValueError("Code, configuration or data changed. Use a fresh run directory.")
    save(file, record)
    splits = make_target_splits(d.target_key, split_seed=cfg["split_seed"])
    save(folder / "partitions.json", {k: splits[k+"_idx"] for k in splits["partitions"]})
    dev = splits["dev_idx"]
    y = d.delta[dev]
    panel = Panel(dev, y, d.target_col[dev], M.significant_gene_mask(y, d.control_delta))
    floor = np.maximum(d.control_delta.std(0, ddof=1), 1.e-4)
    summaries = []
    first_plan = None
    for start in cfg["start_seeds"]:
        plan, summary = one_start(d, splits, cfg, folder, start, panel, floor)
        if first_plan is None:
            first_plan = plan
        summaries.append(summary)
    # Supervised use of the complete training set is deliberately deferred until
    # every replay and every model choice is finished.
    update(folder / "status.json", stage="supervised_comparison")
    supervised(d, splits, cfg, folder, floor, panel, first_plan)
    diff = {k: average([s["vs_random"][k] for s in summaries]) for k in cfg["policies"]}
    save(folder / "summary.json", {"starts": cfg["start_seeds"], "vs_random_mean": diff,
                                   "by_start": summaries})
    update(folder / "status.json", stage="completed", starts=len(summaries))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--line", choices=FILES, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--config", type=Path, default=ROOT / "configs/phase25.json")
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

