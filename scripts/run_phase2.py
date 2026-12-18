"""Phase 2 -- uncertainty estimation and the 10-round active-learning benchmark.

    python scripts/run_phase2.py --cell-line K562
    python scripts/run_phase2.py --cell-line K562 --quick     # smaller budget, smoke test

Items 7-14. Writes outputs/phase2_corrected/<cell_line>/. Phase 1 and Phase 1.5 are never touched.

Protocol, fixed before any policy runs so no policy can be tuned against it:
  * initial labelled seed and candidate pool come from train only; the evaluation set comes
    from dev and is disjoint from the pool; `final` is never read here.
  * 10 rounds x 20 distinct labels = 200, enforced by oracle.VirtualOracle.
  * every policy retrains an identical 3-member ensemble with the same fixed epoch budget,
    so differences come from *which* labels were acquired, not from training luck.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from virtualcell import acquisition as A                                 # noqa: E402
from virtualcell import ensemble as E                                    # noqa: E402
from virtualcell import features as F                                    # noqa: E402
from virtualcell import metrics as M                                     # noqa: E402
from virtualcell.splits import training_view
from virtualcell.data import load_perturbation_data                      # noqa: E402
from virtualcell.oracle import VirtualOracle                             # noqa: E402
from virtualcell.splits import (make_active_learning_split,              # noqa: E402
                                make_target_splits)
from virtualcell.train import TrainConfig, detect_device, save_json      # noqa: E402

FILES = {"K562": "K562_essential_normalized_bulk_01.h5ad",
         "RPE1": "rpe1_normalized_bulk_01.h5ad"}
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def find_data_dir(explicit=None):
    cands = ([explicit] if explicit else []) + [os.path.join(ROOT, "data"),
                                                "/kaggle/working/data"]
    if os.path.isdir("/kaggle/input"):
        for d in sorted(os.listdir("/kaggle/input")):
            cands += [f"/kaggle/input/{d}", f"/kaggle/input/{d}/data"]
    for c in cands:
        if c and any(os.path.exists(os.path.join(c, f)) for f in FILES.values()):
            return c
    raise FileNotFoundError("Replogle H5AD files not found")


def fit_ensemble(delta, tcol, labelled, val_idx, gene_stats, cfg, model_seeds,
                 n_components, device):
    """Refit the feature space on the labelled set only, then train the ensemble.

    The basis must be refitted each round: it is derived from training rows, so freezing
    round 0's basis would go stale, and fitting it over the whole candidate pool would leak.
    """
    fs, f_all = F.build_features(delta, tcol, labelled, gene_stats, n_components)
    ens = E.train_deep_ensemble(f_all, delta, tcol, labelled, val_idx, fs.basis,
                                fs.mean_profile, cfg, model_seeds=model_seeds,
                                device=device, verbose=False)
    return fs, f_all, ens


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell-line", default="K562", choices=list(FILES))
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--split-seed", type=int, default=20261218)
    ap.add_argument("--n-components", type=int, default=32)
    ap.add_argument("--n-initial", type=int, default=300)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=40,
                    help="fixed epoch budget inside the loop; identical for every policy")
    ap.add_argument("--random-seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--tag", default="",
                    help="suffix for the output directory; use it for any run that\n                          is not the primary one, so results are never overwritten")
    args = ap.parse_args()

    if args.quick:
        args.rounds, args.epochs, args.random_seeds = 3, 10, [0, 1]

    out_dir = os.path.join(ROOT, "outputs", "phase2_corrected", args.cell_line + args.tag + ("_quick" if args.quick else ""))
    device, dev_info = detect_device()
    data_dir = find_data_dir(args.data_dir)
    print(f"[env] device={device} gpu={dev_info['gpu_name']}")

    d = load_perturbation_data(os.path.join(data_dir, FILES[args.cell_line]), args.cell_line, fixed_panel=True)
    splits = make_target_splits(d.target_key, split_seed=args.split_seed)
    tcol = d.target_col
    al = make_active_learning_split(splits, n_initial=args.n_initial,
                                    split_seed=args.split_seed)
    print(f"[protocol] initial labelled={al['n_initial']}  candidate pool={al['n_candidates']}"
          f"  fixed eval set={al['n_eval']} (from 'dev', disjoint from pool)")
    print(f"[protocol] {args.rounds} rounds x {args.batch_size} = "
          f"{args.rounds * args.batch_size} labels; 'final' split untouched")

    visible = training_view(d.delta, al["initial_idx"], splits["val_idx"])
    eval_idx = al["eval_idx"]
    sig_eval = M.significant_gene_mask(d.delta[eval_idx], d.control_delta)
    cfg = TrainConfig(seed=0, n_components=args.n_components, select_on="loss",
                      max_epochs=args.epochs, patience=args.epochs)   # fixed budget
    MODEL_SEEDS = (20261218, 7, 101)

    # ================================================================ items 7-9
    print("\n=== items 7-9: three-member deep ensemble and uncertainty calibration ===")
    t0 = time.time()
    fs0, feats0, ens0 = fit_ensemble(visible, tcol, al["initial_idx"],
                                     splits["val_idx"], d.gene_stats,
                                     TrainConfig(seed=0, n_components=args.n_components,
                                                 select_on="pds", max_epochs=400,
                                                 patience=40),
                                     MODEL_SEEDS, args.n_components, device)
    print(f"  trained 3 members on {len(al['initial_idx'])} targets in {time.time()-t0:.1f}s "
          f"(model_seeds={MODEL_SEEDS}, identical training targets)")

    calib_idx = splits["calib_idx"]
    member_preds = ens0.predict(feats0[calib_idx], tcol[calib_idx], device=device)
    mean_pred = member_preds.mean(axis=0)
    unc = E.per_target_uncertainty(member_preds, d.control_delta)
    err = E.per_target_error(mean_pred, d.delta[calib_idx], tcol[calib_idx])
    effect = np.linalg.norm(d.delta[calib_idx], axis=1)

    calib = {}
    for key in ("raw", "noise_adjusted"):
        calib[key] = E.calibration_report(unc[key], err, effect)
        print(f"  uncertainty '{key}':")
        for m in ("mae", "one_minus_pds"):
            print(f"      Spearman vs {m:14s} = {calib[key][f'spearman_{m}']:+.4f}")
        print(f"      Spearman vs effect size  = "
              f"{calib[key]['spearman_uncertainty_vs_effect_size']:+.4f}")
        for band, v in calib[key]["stratified_by_effect_size"].items():
            print(f"      within {band} (n={v['n']:3d}): "
                  f"rho_mae={v.get('spearman_mae', float('nan')):+.4f}")

    # Diagnostics for a weak calibration: is the init-only ensemble simply too agreeable?
    diagnostics = {}
    if not args.quick:
        sel_cfg = TrainConfig(seed=0, n_components=args.n_components, select_on="pds",
                              max_epochs=400, patience=40)
        print("  [diagnostic] bagged ensemble (NOT the reported one -- item 7 fixes the "
              "training targets; this isolates whether init-only members are too similar)")
        bag = E.train_bagged_ensemble(feats0, visible, tcol, al["initial_idx"],
                                      splits["val_idx"], fs0.basis, fs0.mean_profile,
                                      sel_cfg, MODEL_SEEDS, device=device, verbose=False)
        bag_preds = bag.predict(feats0[calib_idx], tcol[calib_idx], device=device)
        bag_unc = E.per_target_uncertainty(bag_preds, d.control_delta)
        bag_err = E.per_target_error(bag_preds.mean(0), d.delta[calib_idx], tcol[calib_idx])
        diagnostics["bagged"] = E.calibration_report(bag_unc["raw"], bag_err, effect)

        print("  [diagnostic] MC dropout, 30 passes on member 1")
        mc = E.mc_dropout_predictions(ens0.members[0], feats0[calib_idx], tcol[calib_idx],
                                      n_passes=30, device=device)
        mc_unc = E.per_target_uncertainty(mc, d.control_delta)
        diagnostics["mc_dropout"] = E.calibration_report(mc_unc["raw"], E.per_target_error(
            mc.mean(0), d.delta[calib_idx], tcol[calib_idx]), effect)

        diagnostics["member_agreement"] = {
            "ensemble_mean_sd_over_genes": float(member_preds.std(axis=0, ddof=1).mean()),
            "bagged_mean_sd_over_genes": float(bag_preds.std(axis=0, ddof=1).mean()),
            "mc_dropout_mean_sd_over_genes": float(mc.std(axis=0, ddof=1).mean()),
            "noise_floor_mean": unc.get("noise_floor_mean"),
        }
        print("  [diagnostic] mean across-member SD: "
              f"init-only={diagnostics['member_agreement']['ensemble_mean_sd_over_genes']:.5f}  "
              f"bagged={diagnostics['member_agreement']['bagged_mean_sd_over_genes']:.5f}  "
              f"mc-dropout={diagnostics['member_agreement']['mc_dropout_mean_sd_over_genes']:.5f}  "
              f"noise floor={unc.get('noise_floor_mean'):.5f}")
        for k in ("bagged", "mc_dropout"):
            print(f"  [diagnostic] {k:11s} Spearman(unc, MAE) = "
                  f"{diagnostics[k]['spearman_mae']:+.4f}")

    ens_metrics = M.evaluate(mean_pred, d.delta[calib_idx], tcol[calib_idx],
                             M.significant_gene_mask(d.delta[calib_idx], d.control_delta))
    single = ens0.members[0].predict_numpy(feats0[calib_idx], tcol[calib_idx], device=device)
    single_metrics = M.evaluate(single, d.delta[calib_idx], tcol[calib_idx],
                                M.significant_gene_mask(d.delta[calib_idx], d.control_delta))
    print(f"  ensemble mean vs single member on calib: PDS "
          f"{ens_metrics['pds_cosine']:.4f} vs {single_metrics['pds_cosine']:.4f}")

    # ================================================================ items 10-14
    print("\n=== items 10-14: 10-round oracle loop ===")

    def run_policy(policy: str, rng_seed: int) -> dict:
        oracle = VirtualOracle(d.delta, al["candidate_idx"], args.batch_size, args.rounds)
        rng = np.random.default_rng(rng_seed)
        labelled = al["initial_idx"].copy()
        current = visible.copy()
        curve, logs = [], []

        fs, feats, ens = fit_ensemble(current, tcol, labelled, splits["val_idx"],
                                      d.gene_stats, cfg, MODEL_SEEDS,
                                      args.n_components, device)
        p = ens.predict_mean(feats[eval_idx], tcol[eval_idx], device=device)
        curve.append(M.evaluate(p, d.delta[eval_idx], tcol[eval_idx], sig_eval))

        for rnd in range(1, args.rounds + 1):
            cands = oracle.remaining_candidates()
            mp = ens.predict(feats[cands], tcol[cands], device=device)
            u = E.per_target_uncertainty(mp, d.control_delta)["raw"]
            pick = A.select_batch(policy, cands, mp.mean(axis=0), u, labelled,
                                  batch_size=args.batch_size, feats=feats[cands],
                                  labelled_feats=feats[labelled], rng=rng)
            current[pick] = oracle.query(pick)                       # labels revealed, budget enforced
            labelled = np.concatenate([labelled, pick])

            fs, feats, ens = fit_ensemble(current, tcol, labelled,
                                          splits["val_idx"], d.gene_stats, cfg,
                                          MODEL_SEEDS, args.n_components, device)
            p = ens.predict_mean(feats[eval_idx], tcol[eval_idx], device=device)
            curve.append(M.evaluate(p, d.delta[eval_idx], tcol[eval_idx], sig_eval))
            logs.append({"round": rnd, "selected_idx": pick.tolist(),
                         "selected_symbols": d.target_symbol[pick].tolist(),
                         "mean_uncertainty_selected": float(
                             u[np.isin(cands, pick)].mean()),
                         "mean_uncertainty_pool": float(u.mean()),
                         "n_labelled_after": int(len(labelled)),
                         "eval_pds": curve[-1]["pds_cosine"],
                         "eval_mae": curve[-1]["mae"]})

        oracle.assert_protocol_satisfied()
        return {"policy": policy, "rng_seed": rng_seed,
                "curve_pds": [c["pds_cosine"] for c in curve],
                "curve_mae": [c["mae"] for c in curve],
                "alc_auc_pds": A.replay_auc([c["pds_cosine"] for c in curve]),
                "alc_auc_mae": A.replay_auc([c["mae"] for c in curve]),
                "rounds": logs, "oracle_audit": oracle.audit()}

    runs = []
    t0 = time.time()
    for s in args.random_seeds:
        print(f"  [random] seed {s} ...", end="", flush=True)
        r = run_policy("random", s); runs.append(r)
        print(f" ALC-AUC(PDS)={r['alc_auc_pds']:.4f}  final PDS={r['curve_pds'][-1]:.4f}")
    for policy in ("uncertainty", "diversity", "combined"):
        print(f"  [{policy}] ...", end="", flush=True)
        r = run_policy(policy, 0); runs.append(r)
        print(f" ALC-AUC(PDS)={r['alc_auc_pds']:.4f}  final PDS={r['curve_pds'][-1]:.4f}")
    print(f"  loop wall time: {time.time()-t0:.0f}s")

    rand = [r for r in runs if r["policy"] == "random"]
    baseline_auc = float(np.mean([r["alc_auc_pds"] for r in rand]))
    baseline_sd = float(np.std([r["alc_auc_pds"] for r in rand], ddof=1)) if len(rand) > 1 else 0.0

    print(f"\n=== ALC-AUC on the fixed evaluation set ({len(eval_idx)} targets) ===")
    print(f"{'policy':14s} {'ALC-AUC(PDS)':>13s} {'vs random':>11s} {'final PDS':>10s} "
          f"{'ALC-AUC(MAE)':>13s}")
    print("-" * 66)
    print(f"{'random (x' + str(len(rand)) + ')':14s} {baseline_auc:13.4f} "
          f"{'--':>11s} {np.mean([r['curve_pds'][-1] for r in rand]):10.4f} "
          f"{np.mean([r['alc_auc_mae'] for r in rand]):13.4f}")
    verdict = {}
    for r in runs:
        if r["policy"] == "random":
            continue
        delta_auc = r["alc_auc_pds"] - baseline_auc
        verdict[r["policy"]] = {
            "alc_auc_pds": r["alc_auc_pds"], "delta_vs_random": delta_auc,
            "beats_random": bool(delta_auc > 0),
            "exceeds_random_spread": bool(delta_auc > baseline_sd),
        }
        print(f"{r['policy']:14s} {r['alc_auc_pds']:13.4f} {delta_auc:+11.4f} "
              f"{r['curve_pds'][-1]:10.4f} {r['alc_auc_mae']:13.4f}")
    print(f"\nrandom-seed spread (sd of ALC-AUC over {len(rand)} seeds): {baseline_sd:.4f}")
    best = max(verdict, key=lambda k: verdict[k]["alc_auc_pds"]) if verdict else None
    if best:
        v = verdict[best]
        print(f"best policy: {best}  delta={v['delta_vs_random']:+.4f}  "
              f"beats random: {v['beats_random']}  "
              f"exceeds seed spread: {v['exceeds_random_spread']}")

    save_json(os.path.join(out_dir, "uncertainty_calibration.json"), {
        "calibration": calib, "diagnostics": diagnostics, "ensemble_metrics": ens_metrics,
        "single_member_metrics": single_metrics, "model_seeds": list(MODEL_SEEDS),
        "n_initial_targets": int(len(al["initial_idx"])),
        "member_meta": ens0.member_metas, "noise_floor_mean": unc.get("noise_floor_mean"),
    })
    save_json(os.path.join(out_dir, "active_learning.json"), {
        "runs": runs, "baseline_alc_auc_pds": baseline_auc,
        "baseline_alc_auc_sd": baseline_sd, "verdict": verdict,
        "protocol": {"rounds": args.rounds, "batch_size": args.batch_size,
                     "total_labels": args.rounds * args.batch_size,
                     "n_initial": al["n_initial"], "n_candidates": al["n_candidates"],
                     "n_eval": al["n_eval"], "epochs_per_fit": args.epochs,
                     "model_seeds": list(MODEL_SEEDS),
                     "eval_from": "dev", "pool_from": ["train"], "auc_first_round": 1,
                     "uncertainty": "raw",
                     "final_split_used": False},
        "split_seed": args.split_seed, "dataset_fingerprint": d.fingerprint,
        "env": dev_info,
    })
    np.savez_compressed(os.path.join(out_dir, "uncertainty_calib.npz"),
                        uncertainty_raw=unc["raw"],
                        uncertainty_noise_adjusted=unc["noise_adjusted"],
                        mae=err["mae"], one_minus_pds=err["one_minus_pds"],
                        effect_size=effect, target_symbol=d.target_symbol[calib_idx])
    print(f"\nsaved -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
