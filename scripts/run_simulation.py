"""Run a real paired loop or inspect a stored run without fitting any models."""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "POLARS_MAX_THREADS"):
    os.environ[key] = "1"

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from virtualcell.services.simulation_service import SimulationService
from virtualcell.simulation.protocol import SimulationConfig


def progress(event):
    values = " ".join(f"{k}={'nan' if v is None else format(v, '.5f')}"
                      for k, v in event["latest_pds"].items())
    print(f"LIVE {event['dataset']} round {event['round']:2d}/10 "
          f"labelled={event['labelled']} PDS {values}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    service = SimulationService()
    p.add_argument("--line", dest="dataset", choices=service.list_datasets())
    p.add_argument("--policy", choices=service.list_policies())
    p.add_argument("--model", choices=service.list_models())
    p.add_argument("--ensemble", choices=service.list_ensembles())
    p.add_argument("--seed", type=int, dest="split_seed", help="Fresh train/dev partition")
    p.add_argument("--split-mode", choices=("random", "grouped"))
    p.add_argument("--start-seed", type=int, help="Initial labels within train")
    p.add_argument("--random-seeds", type=int, nargs="+")
    p.add_argument("--config", type=Path)
    p.add_argument("--output", type=Path, help="New live results JSON for replay")
    p.add_argument("--replay", type=Path)
    p.add_argument("--plot", type=Path, help="PNG of PDS learning curves; redrawn every live round")
    p.add_argument("--view", type=Path, help="New local HTML chart which refreshes each round")
    p.add_argument("--metric", choices=("pds", "mae", "des_surrogate", "delta_pearson_degs"),
                   default="pds", help="Chart metric")
    p.add_argument("--verify-native", action="store_true", help="Check the last live round with cell-eval2")
    p.add_argument("--verify-dataset", action="store_true", help="Check replay against the local archive")
    args = vars(p.parse_args())
    view, metric = args.pop("view"), args.pop("metric")
    native, verify = args.pop("verify_native"), args.pop("verify_dataset")
    replay, plot = args.pop("replay"), args.pop("plot")
    opts = {k: v for k, v in args.items() if v is not None}
    for dest, ext in ((view, ".html"), (plot, ".png")):
        if dest and (dest.exists() or dest.suffix.lower() != ext):
            p.error(f"Supply a new {ext} path for {dest}")
    if verify and not replay:
        p.error("--verify-dataset is a replay option")
    if replay and native:
        p.error("--verify-native needs live predictions")

    def draw(mode):
        if not (plot or view):
            return
        from virtualcell.simulation.plotting import plot_learning_curves
        c = service.get_run_metadata()["config"]
        title = (f"{c['dataset']}  /  {c['model']}  /  {c['policy']}  /  "
                 f"{c.get('split_mode', 'random')} split {c['split_seed']}")
        if c.get("ensemble", "dynamic") != "dynamic":
            title = f"{c['dataset']} / {c['ensemble']} / {c['policy']} / {c['split_seed']}"
        plot_learning_curves(service.get_learning_curves(), plot, view=view,
                             mode=mode, metric=metric, title=title)

    if replay:
        if opts:
            p.error("--replay cannot be mixed with live options")
        print("REPLAY", service.load_replay(replay, verify_dataset=verify))
        summary = service.get_baseline_comparison()
        draw("replay")
    else:
        output = opts.pop("output", None)
        if output and (output.exists() or output.suffix.lower() != ".json"):
            p.error(f"Supply a new .json file for {output}")
        config = SimulationConfig.from_file(opts.pop("config", ROOT/"configs/simulation.json"), **opts)
        start = perf_counter()

        def on_round(event):
            progress(event)
            draw("live")

        on_round(service.initialize_simulation(config))
        if view:
            print(f"Open the live chart at {view.resolve().as_uri()}", flush=True)
        summary = service.run_full_simulation(on_round)
        print(f"Live wall time {perf_counter()-start:.2f} seconds")
        if output:
            service.export_results(output)
            print(f"Saved {output}")
        if native:
            check = service.verify_native_scores()
            print(json.dumps(check, allow_nan=False))
            if not check["within_tolerance"]:
                raise SystemExit("Review native metric discrepancy")
    keys = ("n_rounds", "complete", "alc_auc", "random_auc_mean", "random_auc_sd",
            "pds_gain_auc_absolute", "pds_gain_auc_relative")
    print(json.dumps({k: summary[k] for k in keys}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
