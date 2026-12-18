"""Time two genuine, sequential live loops in the same process and verify replay."""
import argparse
import json
from time import perf_counter
from run_simulation import ROOT, Path, SimulationService, progress


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True, help="New directory for results")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--split-mode", choices=("random", "grouped"), default="random")
    p.add_argument("--ensemble", choices=SimulationService.list_ensembles(), default="dynamic")
    p.add_argument("--model", choices=SimulationService.list_models(), default="phase30")
    p.add_argument("--policy", choices=SimulationService.list_policies(), default="calibrated_hybrid")
    p.add_argument("--random-seeds", type=int, nargs="+", default=[0])
    p.add_argument("--verify-native", action="store_true",
                   help="Compare the last selected round against native cell-eval2")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    service = SimulationService(ROOT)
    rows = []
    for line in service.list_datasets():
        start = perf_counter()
        progress(service.initialize_simulation(dataset=line, split_seed=args.seed,
                 model=args.model, ensemble=args.ensemble, split_mode=args.split_mode, policy=args.policy, random_seeds=args.random_seeds))
        summary = service.run_full_simulation(progress)
        seconds = perf_counter()-start
        path = args.output/f"{line}.json"
        record = service.export_results(path)
        if not summary["complete"] or any(
                a["labels_revealed"] != 200 or not a["no_duplicate_labels"]
                for a in record["audit"].values()):
            raise AssertionError("Incomplete run or invalid budget")
        rho = service.get_evaluation_metrics()["uncertainty"]
        row = {"dataset": line, "config": record["config"], "seconds": seconds,
               "alc_auc": summary["alc_auc"], "random_mean": summary["random_auc_mean"],
               "random_sd": summary["random_auc_sd"], "gain": summary["pds_gain_auc_absolute"],
               "final_pds": summary["final"], "final_spearman": {
                   name: v["spearman"] for name, v in rho.items()}}
        if args.verify_native:
            row["native_check"] = service.verify_native_scores()
        rows.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
        viewer = SimulationService()
        viewer.load_replay(path, verify_dataset=True)
        if viewer.get_baseline_comparison() != summary:
            raise AssertionError("Live and replay metrics differ")
    (args.output/"benchmark.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8")
    if args.verify_native and not all(r["native_check"]["within_tolerance"] for r in rows):
        raise SystemExit("Review cell-eval2 discrepancies in benchmark.json")


if __name__ == "__main__":
    main()
