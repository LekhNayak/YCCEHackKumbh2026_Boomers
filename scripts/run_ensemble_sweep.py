"""One CPU worker. Save progress each round and complete results each split."""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "POLARS_MAX_THREADS"):
    os.environ[key] = "1"

import argparse
from itertools import zip_longest
from pathlib import Path
import sys
from time import perf_counter

from ensemble_jobs import ROOT, LINES, manifest, now, read, report, write

sys.path.insert(0, str(ROOT/"src"))


def parity(record):
    """Check reconstructed dynamic results against old live runs after evaluation."""
    cfg = record["config"]
    line, seed = cfg["dataset"], cfg["split_seed"]
    base = ROOT/"outputs/live_demo"
    directory = base/"confirmation_777" if seed == 777 else base/"calibrated_comparison"/str(seed)
    reference = read(directory/f"{line}.json")
    if not reference:
        return {"available": False}
    key = record["weights"]["dynamic"]
    if (record["fingerprint"] != reference["fingerprint"] or
            any(record[k] != reference[k] for k in ("initial_indices", "pool_indices", "evaluation_indices"))):
        raise ValueError("Historical partition or dataset mismatch")
    checks = {}
    for arm in reference["history"]:
        if arm == "selected":
            run = record["selected"][key]
            curve = run["curve"]
        else:
            run = record["random"][arm.split(":")[1]]
            curve = run["curves"][key]
        checks[arm] = {"identical_batches": run["batches"] == [
            r["indices"] for r in reference["history"][arm]],
            "max_pds_difference": max(abs(x["pds"]-y["pds"]) for x, y in
                                      zip(curve, reference["curves"][arm], strict=True))}
    return {"available": True, "checks": checks, "match": all(
        x["identical_batches"] and x["max_pds_difference"] < 1.e-8 for x in checks.values())}


def run(line, folder):
    dest = folder/line
    dest.mkdir(exist_ok=True)
    status = dest/"status.json"
    def update(stage, **details):
        write(status, {"updated":now().isoformat(), "stage":stage, **details})
    update("loading", dataset=line)
    try:
        from virtualcell.services.datasets import load_dataset
        from virtualcell.simulation.comparison import compare_split, comparison_rows
        from virtualcell.simulation.protocol import SimulationConfig
        meta = read(folder/"manifest.json")
        if meta != manifest():
            raise ValueError("Source or configuration changed since launch")
        spec = dict(meta["protocol"])
        old, new = spec.pop("historical"), spec.pop("fresh")
        if not old or not new or len(set(old+new)) != len(old)+len(new):
            raise ValueError("Historical and fresh seeds must be distinct")
        order = [k for pair in zip_longest(old, new) for k in pair if k is not None]
        data = load_dataset(line)
        for done, seed in enumerate(order):
            cohort = "historical" if seed in old else "fresh"
            path = dest/f"split_{seed}.json"
            config = SimulationConfig(dataset=line, split_seed=seed, **spec)
            if path.exists():
                saved = read(path)
                if (saved["config"] != config.as_dict() or saved["fingerprint"] != data.fingerprint
                        or saved["rows"] != comparison_rows(saved, cohort)):
                    raise ValueError(f"Invalid completed split {seed}")
                continue
            def progress(arm, rnd):
                update("running", dataset=line, completed_splits=done, total_splits=len(order),
                       seed=seed, cohort=cohort, arm=arm, round=rnd)
            t0 = perf_counter()
            record = compare_split(data, config, progress)
            record["seconds"] = perf_counter()-t0
            record["rows"] = comparison_rows(record, cohort)
            if cohort == "historical":
                record["parity"] = parity(record)
            write(path, record)
            report(folder, (line,))
            print(line, seed, cohort, round(record["seconds"], 1), "seconds",
                  "dynamic parity", record.get("parity", {}).get("match"), flush=True)
        report(folder, (line,))
        update("completed", dataset=line, completed_splits=len(order), total_splits=len(order))
    except Exception as exc:
        update("failed", dataset=line, error=repr(exc))
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--line", choices=LINES, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.line, args.out)
