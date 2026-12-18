"""MED-01 Stage 1. Paired evaluation with a frozen Phase 2.6 comparison."""
from __future__ import annotations

import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "POLARS_MAX_THREADS"):
    os.environ[key] = "1"

import argparse
import csv
import gc
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cell_eval2
import numpy as np
import torch
import xgboost
import sklearn

from virtualcell.data import load_perturbation_data
from virtualcell.splits import make_target_splits, check_no_leakage
from virtualcell.phase26.fidelity import variants
from virtualcell.phase27.ensemble import (Heterogeneous, ablations, fit_mixture,
                                         restore_prediction, validation_correction, combine)
from virtualcell.phase27.evaluator import Evaluator, ControlNull
from virtualcell.replay25 import save, update
from run_phase25 import FILES

REFERENCE = {"K562": ("deep", "blend"), "RPE1": ("kernel", "consensus")}
PRIMARY = ("pds_cosine", "pds_l1", "mae", "des_overlap_proxy", "des_offtarget_proxy",
           "direction_at_de_proxy", "delta_pearson_degs_proxy")


def manifest(d, cfg):
    h = hashlib.sha256()
    for p in sorted((ROOT / "src/virtualcell").rglob("*.py")) + [Path(__file__)]:
        h.update(p.read_bytes())
    return {"dataset": d.fingerprint, "line": d.cell_line, "config": cfg,
            "cell_eval2": cell_eval2.__version__, "xgboost": xgboost.__version__,
            "torch": str(torch.__version__), "numpy": np.__version__,
            "sklearn": sklearn.__version__, "code_sha256": h.hexdigest(),
            "selection": "OOF training folds for blend, validation for correction only",
            "panel": "dev", "final_scored": False, "de_source": "control z, BH 5%, abs shift",
            "official_wilcoxon_des": None}


def reference(d, splits, cfg, model, floor):
    """Reconstruct frozen 2.6 recipe and, where available, verify its archived predictions."""
    line, q = d.cell_line, splits["dev_idx"]
    recipe, key = REFERENCE[line]
    pred = next(variants(model.neural, q, recipe, floor, [key]))[1]
    archive = ROOT / "outputs/phase26" / cfg["reference"] / line
    path = archive / "supervised_dev.npz"
    if not path.exists():
        return pred, "Reproduced using frozen Phase 2.6 settings"
    meta = json.loads((archive / "manifest.json").read_text())
    prior = json.loads((archive / "partitions.json").read_text())
    if (meta["dataset"] != d.fingerprint or
            any(not np.array_equal(splits[k+"_idx"], prior[k]) for k in splits["partitions"])):
        raise ValueError("Phase 2.6 used a different archive or partition")
    with np.load(path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(q, saved["indices"])
        np.testing.assert_allclose(pred, saved["prediction"], atol=2.e-5, rtol=2.e-5)
        return saved["prediction"], "Verified archived Phase 2.6 prediction and target order"


def differences(a, b):
    return {k: a[k]-b[k] if a[k] is not None and b[k] is not None else None for k in PRIMARY}


def evaluate_gates(table):
    result = {}
    new = table["heterogeneous"]
    for name in ("mean", "ridge", "phase26"):
        result[name] = {"difference": differences(new, table[name]),
                        "wins": {k: new[k] < table[name][k] if k == "mae"
                                 else new[k] > table[name][k] for k in PRIMARY[:5]}}
    result["official_cell_level_gate"] = "UNVERIFIED"
    return result


def save_table(folder, table):
    keys = list(next(iter(table.values())))
    with (folder / "ablation.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["model", *keys])
        writer.writeheader()
        for name, row in table.items():
            writer.writerow(dict(row, model=name))


def run(args, folder):
    cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
    if cell_eval2.__version__ != "0.22.0":
        raise RuntimeError("Use cell-eval2==0.22.0 for comparable bulk metric behavior")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)

    def progress(**kw):
        update(folder / "status.json", **kw)

    progress(stage="loading")
    d = load_perturbation_data(str(args.data_dir / FILES[args.line]), args.line, fixed_panel=True)
    meta = manifest(d, cfg)
    path = folder / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != meta:
        raise ValueError("Run configuration, software or archive changed. Choose a fresh run ID.")
    save(path, meta)
    s = make_target_splits(d.target_key, split_seed=cfg["split_seed"])
    check_no_leakage(s)
    save(folder / "partitions.json", {k: s[k+"_idx"] for k in s["partitions"]})
    tr, val, dev = s["train_idx"], s["val_idx"], s["dev_idx"]
    if any(np.intersect1d(a,b).size for i,a in enumerate((tr,val,dev))
           for b in (tr,val,dev)[i+1:]):
        raise ValueError("Target overlap between partitions")
    cols, names, genes, keys = d.target_col, d.target_symbol, d.gene_ensg, d.target_key
    null = ControlNull(d.control_delta)
    floor = np.maximum(d.control_delta.std(0, ddof=1), 1.e-4)
    labels = d.delta[tr]
    mixture = fit_mixture(tr, labels, cols, names, genes, keys, null, floor, cfg, progress)
    weights = mixture["weights"]
    save(folder / "oof.json", mixture)
    progress(stage="training")
    model = Heterogeneous(tr, labels, cols, names, cfg)
    validation = SimpleNamespace(indices=val, evaluator=Evaluator(
        keys[val], genes, cols[val], d.delta[val], null))
    calibration = validation_correction(model, validation, weights, floor, cfg)
    correction = calibration["chosen"]
    del validation
    save(folder / "locked.json", {"weights": weights, "order": mixture["families"],
                                 "correction": correction, "validation": calibration})
    model.save(folder / "model.pt", d.fingerprint, cfg, weights, correction)
    progress(stage="checkpoint_test")
    test_q = val[:12]
    check = combine(model.components(test_q, floor), weights, correction)
    np.testing.assert_allclose(restore_prediction(folder / "model.pt", d, test_q),
                               check, atol=2.e-5, rtol=2.e-5)
    gc.collect()

    # Read dev labels and the archived comparison only after freezing the complete model.
    ev = Evaluator(keys[dev], genes, cols[dev], d.delta[dev], null)
    prior, provenance = reference(d, s, cfg, model, floor)
    parts = model.components(dev, floor)

    def predictions():
        yield "mean", np.broadcast_to(model.g.mean, ev.y.shape)
        yield "ridge", model.ridge(dev)
        yield "phase26", prior
        yield from ablations(parts, weights, correction)
        yield "zero", np.zeros_like(ev.y)

    table, individual = {}, {}
    for method, pred in predictions():
        progress(stage="cell_eval2", model=method)
        table[method], per = ev.score(pred)
        for metric, vec in per.items():
            individual[f"{method}__{metric}"] = vec
        if method == "heterogeneous":
            np.savez_compressed(folder / "predictions_dev.npz", prediction=pred, indices=dev,
                                target_key=np.asarray(keys[dev], dtype=str),
                                gene_ids=np.asarray(genes, dtype=str))
        save(folder / "scores.json", table)
    save_table(folder, table)
    save(folder / "gates.json", evaluate_gates(table))
    np.savez_compressed(folder / "per_target_scores.npz", **individual, indices=dev)
    save(folder / "comparison.json", {"source": provenance, "reference": cfg["reference"],
         "n_train": len(tr), "n_validation": len(val), "n_dev": len(dev),
         "omitted_target_columns": len(np.unique(cols[dev][cols[dev]>=0])),
         "n_panel_genes": len(genes), "checkpoint_verified": True})
    del model, parts, prior, pred
    gc.collect()

    # Fixed data, fixed settings, independent MLP and tree initialization. No reselection.
    robust = []
    for seed in cfg["robustness_seeds"]:
        progress(stage="seed_check", seed=seed)
        seeds = [int(x) for x in np.random.SeedSequence(seed).generate_state(4)]
        fit = Heterogeneous(tr, labels, cols, names, dict(cfg, model_seeds=seeds[:3]),
                            tree_seed=seeds[-1])
        probe = combine(fit.components(dev, floor), weights, correction)
        result, _ = ev.score(probe)
        recipe, variant = REFERENCE[args.line]
        ref = next(variants(fit.neural, dev, recipe, floor, [variant]))[1]
        old, _ = ev.score(ref)
        robust.append({"seed": seed, "model_seeds": seeds, "heterogeneous": result,
                       "phase26": old, "difference": differences(result, old)})
        save(folder / "seed_checks.json", robust)
        del fit, probe, ref
    progress(stage="completed", models=len(table), seed_checks=len(robust))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--line", choices=FILES, required=True)
    ap.add_argument("--config", type=Path, default=ROOT/"configs/phase27.json")
    ap.add_argument("--data-dir", type=Path, default=ROOT/"data")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    folder = args.out / args.line
    folder.mkdir(parents=True, exist_ok=True)
    try:
        run(args, folder)
    except Exception as err:
        update(folder / "status.json", stage="failed", error=str(err))
        traceback.print_exc()
        sys.exit(1)

