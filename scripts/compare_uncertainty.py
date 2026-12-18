"""Compare candidate uncertainty estimators on the calibration partition (item 9 follow-up).

    python scripts/compare_uncertainty.py --cell-line K562

The three-member init-only ensemble of item 7 is what Phase 2 reports. This script asks a
separate question honestly: *is ensemble disagreement the best available signal?* It scores
every estimator on the same calib partition with the same ensemble, so the comparison is
like-for-like.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from virtualcell import ensemble as E                                    # noqa: E402
from virtualcell import features as F                                    # noqa: E402
from virtualcell.splits import training_view
from virtualcell.data import load_perturbation_data                      # noqa: E402
from virtualcell.splits import (make_active_learning_split,              # noqa: E402
                                make_target_splits)
from virtualcell.train import TrainConfig, detect_device, save_json      # noqa: E402

FILES = {"K562": "K562_essential_normalized_bulk_01.h5ad",
         "RPE1": "rpe1_normalized_bulk_01.h5ad"}
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell-line", default="K562", choices=list(FILES))
    ap.add_argument("--split-seed", type=int, default=20261218)
    ap.add_argument("--n-components", type=int, default=32)
    ap.add_argument("--n-initial", type=int, default=300)
    args = ap.parse_args()

    device, _ = detect_device()
    d = load_perturbation_data(os.path.join(ROOT, "data", FILES[args.cell_line]),
                               args.cell_line, fixed_panel=True)
    splits = make_target_splits(d.target_key, split_seed=args.split_seed)
    al = make_active_learning_split(splits, n_initial=args.n_initial,
                                    split_seed=args.split_seed)
    tcol = d.target_col
    visible = training_view(d.delta, al["initial_idx"], splits["val_idx"])
    fs, feats = F.build_features(visible, tcol, al["initial_idx"], d.gene_stats,
                                 args.n_components)

    cfg = TrainConfig(seed=0, n_components=args.n_components, select_on="pds",
                      max_epochs=400, patience=40)
    print(f"[{args.cell_line}] training the item-7 ensemble on "
          f"{len(al['initial_idx'])} targets ...")
    ens = E.train_deep_ensemble(feats, visible, tcol, al["initial_idx"], splits["val_idx"],
                                fs.basis, fs.mean_profile, cfg, device=device, verbose=False)

    calib = splits["calib_idx"]
    mp = ens.predict(feats[calib], tcol[calib], device=device)
    unc = E.per_target_uncertainty(mp, d.control_delta)
    err = E.per_target_error(mp.mean(0), d.delta[calib], tcol[calib])
    effect = np.linalg.norm(d.delta[calib], axis=1)

    estimators = {
        "ensemble_raw": unc["raw"],
        "ensemble_noise_adjusted": unc["noise_adjusted"],
        "ensemble_snr": unc["snr"],
        "feature_distance_k10": E.feature_distance_uncertainty(
            feats[calib], feats[al["initial_idx"]], k=10),
        "feature_distance_k1": E.feature_distance_uncertainty(
            feats[calib], feats[al["initial_idx"]], k=1),
    }

    print(f"\ncalibration partition: {len(calib)} targets, "
          f"noise floor {unc['noise_floor_mean']:.5f}, "
          f"mean member SD {mp.std(0, ddof=1).mean():.5f}")
    hdr = (f"{'estimator':26s} {'rho(MAE)':>9s} {'rho(1-PDS)':>11s} "
           f"{'rho(effect)':>12s} {'q1':>7s} {'q2':>7s} {'q3':>7s}")
    print("\n" + hdr); print("-" * len(hdr))
    report = {}
    for name, u in estimators.items():
        r = E.calibration_report(u, err, effect)
        report[name] = r
        bands = r["stratified_by_effect_size"]
        cells = [bands.get(f"effect_q{i}", {}).get("spearman_mae", float("nan"))
                 for i in (1, 2, 3)]
        print(f"{name:26s} {r['spearman_mae']:+9.4f} {r['spearman_one_minus_pds']:+11.4f} "
              f"{r['spearman_uncertainty_vs_effect_size']:+12.4f} "
              + " ".join(f"{c:+7.3f}" for c in cells))

    print("\nrho(effect) shows how much an estimator is merely re-discovering effect size;")
    print("q1-q3 are within-stratum rho(MAE), the honest test of information beyond it.")

    best = max(report, key=lambda k: report[k]["spearman_mae"])
    print(f"\nstrongest overall correlation with held-out MAE: {best} "
          f"({report[best]['spearman_mae']:+.4f})")

    out = os.path.join(ROOT, "outputs", "phase2_corrected", args.cell_line)
    save_json(os.path.join(out, "uncertainty_estimator_comparison.json"), {
        "cell_line": args.cell_line, "split_seed": args.split_seed,
        "n_calib": int(len(calib)), "noise_floor_mean": unc["noise_floor_mean"],
        "mean_member_sd": float(mp.std(0, ddof=1).mean()),
        "reports": report, "best_by_spearman_mae": best,
    })
    np.savez_compressed(os.path.join(out, "uncertainty_estimators.npz"),
                        **estimators, mae=err["mae"],
                        one_minus_pds=err["one_minus_pds"], effect_size=effect)
    print(f"saved -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
