"""Paired offline audit of Hybrid and calibrated Hybrid on the six development splits.

Refit selected and Random 0 from scratch. Before comparing to the archived five
Random seeds, check that every Random 0 query and score matches the archive.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

from run_simulation import ROOT, SimulationService
from virtualcell.services.simulation_service import _validate_replay
from virtualcell.services.datasets import load_dataset

SEEDS = (101, 202, 303, 404, 505, 2026)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit_archive(root, model, seed, data):
    folder = root/"validation"/f"{model}_{seed}"
    path = folder/f"{data.cell_line}.json"
    if not path.exists() and (model, seed) == ("phase30", 2026):
        path = root/"phase30_2026"/path.name
    old = read(path)
    _validate_replay(old, data)
    cfg, s = old["config"], old["summary"]
    if (cfg["model"] != model or cfg["split_seed"] != seed or cfg["policy"] != "hybrid"
            or cfg["random_seeds"] != list(range(5)) or not s["complete"]
            or cfg.get("split_mode", "random") != "random"):
        raise ValueError(f"Wrong reference protocol at {path}")
    evidence = next(x for x in read(folder/"benchmark.json") if x["dataset"] == data.cell_line)
    if (s["alc_auc"] != evidence["alc_auc"] or s["final"] != evidence["final_pds"]
            or s["random_auc_mean"] != evidence["random_mean"]
            or s["pds_gain_auc_absolute"] != evidence["gain"]):
        raise ValueError(f"Reference results do not match {path}")
    return old


def compare(service, ref, path):
    c = dict(ref["config"], policy="calibrated_hybrid", random_seeds=[0])
    start = perf_counter()
    service.initialize_simulation(**c)
    service.run_full_simulation()
    elapsed = perf_counter()-start
    live = service.export_results(path)
    for key in ("initial_indices", "evaluation_indices", "pool_indices", "fingerprint"):
        if live[key] != ref[key]:
            raise ValueError(f"Reference {key} mismatch")
    arm = "random:0"
    batches = lambda r: [row["indices"] for row in r["history"][arm]]
    if batches(live) != batches(ref):
        raise ValueError("Reference Random 0 batches changed")
    for metric in ("pds", "mae", "des_surrogate", "delta_pearson_degs"):
        if [r[metric] for r in live["curves"][arm]] != [r[metric] for r in ref["curves"][arm]]:
            raise ValueError(f"Reference Random 0 {metric} changed")
    auc = live["summary"]["alc_auc"]["selected"]
    raw = ref["summary"]["alc_auc"]["selected"]
    random = ref["summary"]["random_auc_mean"]
    out = {"dataset": c["dataset"], "seed": c["split_seed"], "seconds": elapsed,
           "hybrid": raw, "calibrated_hybrid": auc, "random_mean_5": random,
           "change": auc-raw, "gain": auc-random, "random_0_reproduced": True,
           "ridge": live["summary"]["alc_auc"]["ridge"],
           "final_gain": live["summary"]["final"]["selected"] - ref["summary"]["random_mean_curve"][-1],
           "rho": service.get_evaluation_metrics()["uncertainty"]["calibrated"]["spearman"]}
    if c["split_seed"] == 2026:
        out["native_check"] = service.verify_native_scores()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT/"outputs/live_demo")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    service = SimulationService()
    report = {}
    for line in service.list_datasets():
        data = load_dataset(line)
        rows = []
        for seed in SEEDS:
            audit_archive(args.root, "phase26", seed, data)
            ref = audit_archive(args.root, "phase30", seed, data)
            folder = args.output/str(seed)
            row = compare(service, ref, folder/f"{line}.json")
            rows.append(row)
            print(json.dumps(row, allow_nan=False), flush=True)
            (folder/f"{line}_comparison.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
        report[line] = dict(means={k: mean(r[k] for r in rows) for k in
                             ("hybrid", "calibrated_hybrid", "random_mean_5", "gain",
                              "change", "final_gain", "rho", "ridge")},
                            gain_sd=stdev(r["gain"] for r in rows),
                            wins=sum(r["gain"] > 0 for r in rows), splits=rows)
    (args.output/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False),
                                             encoding="utf-8")


if __name__ == "__main__":
    main()
