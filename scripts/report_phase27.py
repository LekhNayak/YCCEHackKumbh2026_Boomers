"""Build a Stage 1 report and combined CSV from two completed benchmark runs."""
from pathlib import Path
import argparse
import csv
import json
import statistics
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LABEL = {"heterogeneous": "MLP + kernel + XGBoost", "mean": "Perturbation-Mean",
         "ridge": "Ridge-Linear", "phase26": "Phase 2.6", "zero": "Control (zero)",
         "mlp": "Residual MLP ensemble", "kernel": "Kernel ridge",
         "xgboost": "XGBoost", "without_mlp": "Without MLP",
         "without_kernel": "Without kernel", "without_xgboost": "Without XGBoost",
         "equal_weights": "Equal weights", "unadjusted": "Without correction"}
KEYS = ("pds_cosine", "pds_l1", "des_overlap_proxy", "des_offtarget_proxy",
        "mae", "direction_at_de_proxy", "delta_pearson_degs_proxy")
HEAD = ["| Predictor | PDS cosine ↑ | PDS L1 ↑ | DES proxy ↑ | DES off-target ↑ | MAE ↓ | Sign ↑ | Δ Pearson ↑ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def score_row(k, r):
    name = LABEL[k]
    return "| " + name + " | " + " | ".join(
        f"{r[m]:.5f}" if r[m] is not None else "NA" for m in KEYS) + " |"


def interval(a, b):
    """Bootstrap already-scored pairs. No re-ranking or claims of independent panels."""
    rng = np.random.default_rng(193)
    diff = a-b
    ix = rng.integers(0, len(diff), size=(2000, len(diff)))
    lo, hi = np.quantile(diff[ix].mean(1), [.025, .975])
    return f"{diff.mean():+.5f} [{lo:+.5f}, {hi:+.5f}]"


def make_report(base):
    lines = ["# MED-01 | Stage 1 prediction benchmark", "",
             f"Run `{base.name}` · K562 and RPE1 · development panels · cell-eval2 0.22.0", "",
             "## What was tested", "",
             "The benchmark compares a residual MLP ensemble, kernel ridge regression and "
             "XGBoost combined by a weighted mean against the same targets and baselines used in Phase 2.6. "
             "Higher PDS and DE overlap are better. Lower MAE is better.", "",
             "**Scope of the scores.** The installed cell-eval2 package computed both PDS variants "
             "and MAE on signed pseudobulk profiles. The package also computed overlap on locally "
             "estimated significant gene sets. The source files contain no cell-level distributions "
             "or matched Wilcoxon tables, so official Wilcoxon DES and the organizer’s composite remain unverified. "
             "The previous field `des_surrogate` measured sign agreement. It appears separately as Sign.", "",
             "## Results", ""]
    records, extras, conclusions = [], [], []
    for line in ("K562", "RPE1"):
        d = base/line
        if read(d/"status.json")["stage"] != "completed":
            raise RuntimeError(f"Incomplete worker for {line}")
        table = read(d/"scores.json")
        audit, locked, meta = [read(d/k) for k in ("comparison.json", "locked.json", "manifest.json")]
        if not audit["checkpoint_verified"] or meta["final_scored"]:
            raise ValueError("Unexpected evaluation state")
        h, old = table["heterogeneous"], table["phase26"]
        records.extend(dict(cell_line=line, model=k, **table[k]) for k in LABEL)
        weights = " / ".join(f"{v:.0%}" for v in locked["weights"])
        win = all(h[m] > table[k][m] for m in KEYS[:4] for k in ("mean", "ridge"))
        win &= all(h["mae"] < table[k]["mae"] for k in ("mean", "ridge"))
        if win:
            conclusions.append(f"**{line}** beat Mean and Ridge on both PDS measures, both overlap proxies and MAE.")
        else:
            conclusions.append(f"**{line}** missed one or more local comparisons against Mean or Ridge.")
        if (h["pds_cosine"] < table["without_xgboost"]["pds_cosine"] and
                h["des_overlap_proxy"] < table["without_xgboost"]["des_overlap_proxy"] and
                h["mae"] < table["without_xgboost"]["mae"]):
            conclusions[-1] += " Adding XGBoost reduced MAE but lowered cosine PDS and the DES proxy."
        lines += [f"### {line}", "",
                  f"{audit['n_train']} training targets · {audit['n_validation']} validation targets · "
                  f"{audit['n_dev']} development targets · {audit['n_panel_genes']:,} readouts", "",
                  f"MLP / kernel / XGBoost weights were {weights}. Validation selected "
                  f"`{locked['correction']}`. {audit['source']}.", "",
                  *HEAD, *[score_row(k, table[k]) for k in ("zero", "mean", "ridge", "phase26", "heterogeneous")],
                  "", ("The ensemble beats both mandatory baselines on both PDS measures, MAE and both "
                       "local overlap measures." if win else "The ensemble does not clear every local comparison. "
                       "See the individual metrics above."), "",
                  "Relative to Phase 2.6, the changes were "
                  f"{h['pds_cosine']-old['pds_cosine']:+.5f} cosine PDS, "
                  f"{h['pds_l1']-old['pds_l1']:+.5f} L1 PDS, "
                  f"{h['des_overlap_proxy']-old['des_overlap_proxy']:+.5f} DES proxy and "
                  f"{h['mae']-old['mae']:+.5f} MAE.", "",
                  f"**DE coverage.** The proxy called an average of {h['mean_pred_calls']:.1f} genes per "
                  f"prediction against {h['mean_real_calls']:.1f} in the reference. "
                  f"{h['n_pred_nonempty']} predictions and {h['n_real_nonempty']} references contained at least "
                  f"one call. Sign and Δ Pearson used {h['n_for_direction']} eligible targets.", ""]
        extras += [f"### {line} ablations", "", *HEAD,
                   *[score_row(k, table[k]) for k in ("heterogeneous","without_mlp","without_kernel",
                       "without_xgboost","equal_weights","unadjusted","mlp","kernel","xgboost")], "",
                   "The change from adding XGBoost to the matched two-family model was "
                   + ", ".join(f"{h[key]-table['without_xgboost'][key]:+.5f} {label}"
                     for key, label in zip(KEYS[:5], ("cosine PDS", "L1 PDS", "DES proxy",
                                                      "off-target DES proxy", "MAE"))) + ".", ""]
        runs = read(d/"seed_checks.json")
        extras += ["#### Sensitivity to initialization", "",
                   "The panel and chosen weights stayed fixed. Each repeat changed all three MLP seeds "
                   "and the XGBoost seed. The Phase 2.6 reference was also refitted with the new MLP seeds.", "",
                   "| Seed | Cosine PDS | L1 PDS | DES proxy | MAE |",
                   "|---|---:|---:|---:|---:|"]
        selected = ["pds_cosine", "pds_l1", "des_overlap_proxy", "mae"]
        for r in runs:
            extras.append(f"| {r['seed']} | " + " | ".join(f"{r['heterogeneous'][k]:.5f}" for k in selected)+" |")
        extras += ["| Mean ± SD | " + " | ".join(
            f"{statistics.mean(vals):.5f} ± {statistics.stdev(vals):.5f}"
            for vals in ([r["heterogeneous"][k] for r in runs] for k in selected))+" |", "",
            "#### Paired change and descriptive 95% intervals", "",
            "Each value is ensemble minus comparator. Intervals resample 2,000 sets of target rows with the "
            "original panel ranks held fixed. They do not capture retraining or panel changes.", "",
            "| Comparator | Cosine PDS | L1 PDS | DES proxy | MAE |", "|---|---:|---:|---:|---:|"]
        with np.load(d/"per_target_scores.npz") as data:
            for name in ("mean", "ridge", "phase26", "without_xgboost"):
                extras.append("| "+LABEL[name]+" | "+" | ".join(interval(
                    data["heterogeneous__"+m], data[name+"__"+m]) for m in selected)+" |")
        extras.append("")
    lines[4:4] = ["## Decision", "", *[f"- {x}" for x in conclusions], ""]
    lines += ["## Ablation study", "",
              "Each leave-one-out comparison removes one family and rescales the remaining weights to sum "
              "to one without retuning. The neural model always has three initializations. Single-family "
              "rows and equal weighting give additional controls. If validation chose raw predictions, "
              "the unadjusted row intentionally equals the full model.", "", *extras,
              "## Evaluation protocol", "",
              "1. Collapse replicates by target. Use the Phase 2.6 five-way partition with seed 20261218. "
              "The supplied X matrices are already signed shifts. Exclude the known invalid RPE1 columns "
              "ATF3 and CCL2. Keep the calibration and reserved final partitions out of this comparison.",
              "2. Fit PCA and the input representation from each training fold alone. The MLP predicts 32 "
              "PCA coefficients with three initializations. XGBoost uses 80 depth-four multi-output trees "
              "on standardized coefficients. Kernel ridge uses observed readout similarities and a symbol "
              "prefix prior. All three use a training-only median for the measured self-coordinate.",
              "3. Choose positive mixture weights on three training folds. Prefer candidates beating Mean "
              "and Ridge on cosine PDS and MAE. Rank by cosine PDS plus off-target overlap plus fractional "
              "MAE improvement over Mean. Use validation only to choose the correction. This local rule is "
              "independent of the organizers’ unpublished scoring rule.",
              "4. Freeze weights and checkpoint before scoring development. Use cell-eval2 bulk functions with "
              "a zero control origin on the signed shift scale, mid-ranks, denominator N−1 and panel-wide "
              "target exclusion for PDS. MAE uses all readouts. Report cosine for historical comparison "
              "and L1 for compatibility with the VCC three-metric profile.",
              "5. Estimate significant readouts separately for predicted and observed profiles using two-sided "
              "control-based z scores and Benjamini–Hochberg at 5%. Rank by absolute shift. For N real calls, "
              "cell-eval2 de_overlap returns the fraction recovered among at most N predicted calls. "
              "Rows with either set empty score zero. The off-target column removes the self readout from both "
              "lists. The large difference between these columns shows how much the self readout can affect "
              "the overlap. Sign and Δ Pearson require at least ten real off-target calls.",
              "", "The same development panel has been examined in earlier cycles. These comparisons do not "
              "establish performance on a fresh blind split. This report covers Stage 1 only.", "",
              "## Reproduction and sources", "",
              "Use `configs/phase27.json` and the original H5AD archives. The repository contains per-target "
              "metrics, the weight search, seed runs and a verified checkpoint in each dataset folder.", "",
              "```powershell", "python -B scripts/phase27_jobs.py start",
              "python -B scripts/phase27_jobs.py status", "python -B scripts/report_phase27.py", "```", "",
              "Arc describes [DES as recovery of the DE set](https://github.com/ArcInstitute/arc-virtual-cell-atlas/blob/main/virtual-cell-challenge/README.md). "
              "The [cell-eval2 metric reference](https://github.com/ArcInstitute/cell-eval2/blob/main/docs/metrics.md) "
              "defines the bulk metrics and overlap calculation. MED-01’s quoted rubric does not specify a "
              "distance, evaluator preset or aggregate formula.", ""]
    (base/"EVAL_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    with (base/"stage1_scores.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    return base/"EVAL_REPORT.md"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path)
    args = ap.parse_args()
    base = ROOT/"outputs/phase27"
    directory = args.run or base/read(base/"latest.json")["run"]
    print(make_report(directory))

