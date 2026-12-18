"""Collect Phase 3.0 artifacts into the comparison table, plots and model manifest."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LINES = ("K562", "RPE1")
METRICS = ("pds_cosine", "pds_l1", "mae", "des_overlap_proxy", "des_offtarget_proxy",
           "direction_at_de_proxy", "delta_pearson_degs_proxy", "dispersion_ratio")
HEAD = {"pds_cosine": "PDS cosine ↑", "pds_l1": "PDS L1 ↑", "mae": "MAE ↓",
        "des_overlap_proxy": "DE overlap proxy ↑",
        "des_offtarget_proxy": "DE off-target proxy ↑",
        "direction_at_de_proxy": "Sign ↑", "delta_pearson_degs_proxy": "Δ Pearson ↑",
        "dispersion_ratio": "Dispersion"}
HEADLINE = ("zero", "mean", "ridge", "phase25", "phase26", "phase27", "phase30",
            "truth")
LABEL = {"zero": "Control (zero)", "mean": "Perturbation-Mean", "ridge": "Ridge-Linear",
         "phase25": "Phase 2.5", "phase26": "Phase 2.6", "phase27": "Phase 2.7",
         "phase30": "**Phase 3.0 (selected)**", "truth": "_Ground truth (bound)_"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {}


def fmt(value, places=5):
    return "—" if value is None else f"{value:.{places}f}"


def table(scores, rows, labels=None):
    labels = labels or {}
    head = "| Predictor | " + " | ".join(HEAD[m] for m in METRICS) + " |\n"
    head += "|---" * (len(METRICS)+1) + "|\n"
    for name in rows:
        if name not in scores:
            continue
        cells = [fmt(scores[name][m]) for m in METRICS]
        head += f"| {labels.get(name, name)} | " + " | ".join(cells) + " |\n"
    return head


def write_csv(folder, data):
    path = folder / "phase30_comparison.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["cell_line", "model", *METRICS, "n_targets"])
        for line, blob in data.items():
            for model, row in blob["scores"].items():
                writer.writerow([line, model, *[row.get(m) for m in METRICS],
                                 row.get("n_targets")])
    return path


def plots(folder, data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    made = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (line, blob) in zip(axes, data.items()):
        scores = blob["scores"]
        for prefix, colour, label in (("gain_", "#3b6ea5", "uniform deviation gain"),
                                      ("adaptive_", "#f28e2b", "magnitude-aware gain")):
            curve = sorted((float(k.split("_")[1]), v) for k, v in scores.items()
                           if k.startswith(prefix))
            if not curve:
                continue
            ax.plot([v["mae"] for _, v in curve], [v["pds_cosine"] for _, v in curve],
                    "o-", color=colour, label=label, ms=4)
            for g, v in curve:
                ax.annotate(f"{g:.2f}", (v["mae"], v["pds_cosine"]), fontsize=6,
                            color=colour, textcoords="offset points", xytext=(3, 3))
        for name, colour in (("mean", "#999999"), ("ridge", "#b07aa1"),
                             ("phase26", "#59a14f"), ("phase27", "#e15759"),
                             ("phase30", "#000000")):
            if name in scores:
                ax.scatter(scores[name]["mae"], scores[name]["pds_cosine"], s=46,
                           color=colour, zorder=3, label=LABEL.get(name, name).strip("*"))
        ax.axvline(scores["mean"]["mae"], ls=":", color="#999999", lw=1)
        ax.set_title(f"{line}: discrimination against error")
        ax.set_xlabel("MAE (lower better)")
        ax.set_ylabel("PDS cosine (higher better)")
        ax.grid(alpha=.25)
    axes[0].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(folder / "gain_tradeoff.png", dpi=150)
    plt.close(fig)
    made.append("gain_tradeoff.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (line, blob) in zip(axes, data.items()):
        for name, row in blob["uncertainty"].get("dev", {}).items():
            if not isinstance(row, dict) or not row.get("bins"):
                continue
            ax.plot([b["mean_signal"]/max(abs(row["bins"][-1]["mean_signal"]), 1e-12)
                     for b in row["bins"]],
                    [b["mean_error"] for b in row["bins"]], "o-", label=name, lw=1.4)
        ax.set_title(f"{line}: held-out error by uncertainty quartile")
        ax.set_xlabel("estimator value, scaled to its own maximum")
        ax.set_ylabel("mean absolute error on dev")
        ax.grid(alpha=.25)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(folder / "uncertainty_calibration.png", dpi=150)
    plt.close(fig)
    made.append("uncertainty_calibration.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (line, blob) in zip(axes, data.items()):
        fam = blob["diagnostics"]["families"]
        names = [k for k in fam if not k.startswith("kernel_")]
        ax.bar(names, [fam[k]["dispersion_ratio"] for k in names], color="#3b6ea5")
        ax.axhline(1., color="#e15759", ls="--", lw=1.2, label="ground-truth dispersion")
        ax.set_title(f"{line}: out-of-fold dispersion against truth")
        ax.set_ylabel("‖pred − mean‖ / ‖truth − mean‖")
        ax.tick_params(axis="x", rotation=30)
        ax.grid(alpha=.25, axis="y")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(folder / "dispersion.png", dpi=150)
    plt.close(fig)
    made.append("dispersion.png")
    return made


def manifest(data, run):
    out = {"phase": "3.0", "run": run, "generated_from": "outputs/phase30/"+run,
           "interface": ["fit", "predict", "predict_members",
                         "predict_with_uncertainty", "save", "load"],
           "loader": "virtualcell.phase30.model.Phase30Model.load(path, data)",
           "requires": "matching H5AD archive, loaded with fixed_panel=True",
           "metric_provenance": {
               "native_cell_eval2": ["pds_cosine", "pds_l1", "mae",
                                     "des_overlap_proxy", "des_offtarget_proxy"],
               "local_surrogate": ["direction_at_de_proxy", "delta_pearson_degs_proxy"],
               "official_wilcoxon_des": None},
           "models": {}}
    for line, blob in data.items():
        locked, cost = blob["locked"], blob["cost"]
        out["models"][line] = {
            "cell_line": line, "checkpoint": f"checkpoints/phase30/{line}/model.pt",
            "source_checkpoint": f"outputs/phase30/{run}/{line}/model.pt",
            "dataset_fingerprint": blob["manifest"]["dataset"],
            "architecture": {"families": list(locked["weights"]),
                             "weights": locked["weights"],
                             "stack_rule": locked["stack_rule"],
                             "correction": locked["correction"],
                             "rank": blob["manifest"]["config"]["rank"],
                             "params": locked["params"]},
            "preprocessing": {"panel": "fixed_panel=True",
                              "features": "fold-local PCA of measured readout columns "
                                          "plus four column statistics, clipped z scores",
                              "feature_order": "stored in the checkpoint"},
            "split_seed": blob["manifest"]["config"]["split_seed"],
            "seeds": {"model": blob["manifest"]["config"]["model_seed"],
                      "robustness": blob["manifest"]["config"]["robustness_seeds"]},
            "rows": {k: locked[k] for k in ("n_train", "n_val", "n_calib", "n_dev")},
            "metrics_dev": {m: blob["scores"]["phase30"].get(m) for m in METRICS},
            "cost": {"fit_seconds": cost.get("seconds", {}).get("fit"),
                     "predict_dev_seconds": cost.get("seconds", {}).get("predict_dev"),
                     "resident_mb": cost.get("rss_mb"),
                     "checkpoint_bytes": locked["checkpoint_bytes"]},
            "final_partition_scored": False}
    return out


def collect(folder):
    data = {}
    for line in LINES:
        sub = folder / line
        if not (sub / "scores.json").exists():
            continue
        data[line] = {name: read(sub / f"{name}.json") for name in
                      ("scores", "gates", "locked", "stacking", "diagnostics",
                       "tuning", "uncertainty", "cost", "manifest")}
        data[line]["seed_checks"] = read(sub / "seed_checks.json") or []
    if not data:
        raise SystemExit("No completed Phase 3.0 worker output in that run.")
    return data


def seed_table(rows):
    if not rows:
        return "_No seed repeats recorded._\n"
    out = "| Seed | PDS cosine | PDS L1 | DE overlap proxy | MAE |\n|---|---:|---:|---:|---:|\n"
    keys = ("pds_cosine", "pds_l1", "des_overlap_proxy", "mae")
    for row in rows:
        out += f"| {row['seed']} | " + " | ".join(
            fmt(row["phase30"][k]) for k in keys) + " |\n"
    vals = {k: np.array([r["phase30"][k] for r in rows], dtype=float) for k in keys}
    out += "| Mean ± SD | " + " | ".join(
        f"{vals[k].mean():.5f} ± {vals[k].std(ddof=1) if len(rows) > 1 else 0.:.5f}"
        for k in keys) + " |\n"
    return out


def report(data, run):
    lines = [f"# Phase 3.0 | Stage 1 comparison\n",
             f"Run `{run}` · {' and '.join(data)} · development panels · cell-eval2 "
             "0.22.0\n"]
    for line, blob in data.items():
        locked, gates = blob["locked"], blob["gates"]
        lines.append(f"\n## {line}\n")
        lines.append(f"\n{locked['n_train']} training targets · {locked['n_val']} "
                     f"validation · {locked['n_calib']} calibration · {locked['n_dev']} "
                     "development\n")
        lines.append(f"\nSelected stacking rule `{locked['stack_rule']}` with weights "
                     f"{locked['weights']} and correction `{locked['correction']}`.\n\n")
        lines.append(table(blob["scores"], HEADLINE, LABEL))
        lines.append("\n### Ablations and the deviation-gain curve\n\n")
        rows = [k for k in blob["scores"] if k.startswith(
            ("phase30_", "without_", "only_", "gain_", "adaptive_"))]
        lines.append(table(blob["scores"], rows))
        lines.append("\n### Sensitivity to initialization\n\n")
        lines.append(seed_table(blob["seed_checks"]))
        lines.append("\n### Paired differences on the same development rows\n\n")
        lines.append("| Comparator | PDS cosine | PDS L1 | DE overlap proxy | MAE |\n")
        lines.append("|---|---:|---:|---:|---:|\n")
        for name in ("mean", "ridge", "phase25", "phase26", "phase27"):
            diff = gates[name]["difference"]
            lines.append(f"| {LABEL.get(name, name)} | " + " | ".join(
                ("+" if (diff[k] or 0) >= 0 else "") + fmt(diff[k])
                for k in ("pds_cosine", "pds_l1", "des_overlap_proxy", "mae")) + " |\n")
        unc = blob["uncertainty"].get("dev", {})
        lines.append("\n### Uncertainty against held-out error\n\n")
        lines.append("| Estimator | ρ(error) | ρ(true magnitude) |\n|---|---:|---:|\n")
        for name, row in unc.items():
            if isinstance(row, dict):
                lines.append(f"| {name} | {fmt(row.get('rho_error'), 3)} | "
                             f"{fmt(row.get('rho_magnitude'), 3)} |\n")
        cost = blob["cost"].get("seconds", {})
        lines.append(f"\nFit {cost.get('fit')} s · development prediction "
                     f"{cost.get('predict_dev')} s · resident "
                     f"{blob['cost'].get('rss_mb')} MB · checkpoint "
                     f"{locked['checkpoint_bytes']/2**20:.1f} MiB · one thread.\n")
    return "".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run")
    ap.add_argument("--base", type=Path, default=ROOT/"outputs/phase30")
    args = ap.parse_args()
    run = args.run or read(args.base / "latest.json").get("run")
    if not run:
        raise SystemExit("Pass --run or complete a run first.")
    folder = args.base / run
    data = collect(folder)
    (folder / "PHASE30_REPORT.md").write_text(report(data, run), encoding="utf-8")
    csv_path = write_csv(folder, data)
    made = plots(folder, data)
    (folder / "model_manifest.json").write_text(
        json.dumps(manifest(data, run), indent=2), encoding="utf-8")
    print("wrote", folder / "PHASE30_REPORT.md", csv_path, *made, sep="\n  ")


if __name__ == "__main__":
    main()
