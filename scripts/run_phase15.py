"""Phase 1.5 -- corrections, re-measured under the five-way split.

    python scripts/run_phase15.py --cell-line K562
    python scripts/run_phase15.py --cell-line K562 --score-final    # once, at the end

Addresses items 1-6: the RPE1 grouping fix, panel-wide PDS exclusion, split_seed separated
from model_seed, the PDS/loss blend chosen on validation, a reserved final split, and
identical splits/features/conventions for baselines and models.

Phase 1 outputs are never touched; everything lands under outputs/phase15/<cell_line>/.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from virtualcell import baselines as B                                   # noqa: E402
from virtualcell import ensemble as E                                    # noqa: E402
from virtualcell import features as F                                    # noqa: E402
from virtualcell import metrics as M                                     # noqa: E402
from virtualcell.data import load_perturbation_data                      # noqa: E402
from virtualcell.splits import make_target_splits, save_splits           # noqa: E402
from virtualcell.train import (TrainConfig, detect_device, save_json,    # noqa: E402
                               train_model)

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
        if c and all(os.path.exists(os.path.join(c, f)) for f in FILES.values()):
            return c
    for c in cands:
        if c and any(os.path.exists(os.path.join(c, f)) for f in FILES.values()):
            return c
    raise FileNotFoundError("Replogle H5AD files not found; looked in " + ", ".join(map(str, cands)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell-line", default="K562", choices=list(FILES))
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--split-seed", type=int, default=20261218)
    ap.add_argument("--model-seed", type=int, default=20261218)
    ap.add_argument("--n-components", type=int, default=32)
    ap.add_argument("--score-final", action="store_true",
                    help="also score the RESERVED final split (do this once)")
    args = ap.parse_args()

    out_dir = os.path.join(ROOT, "outputs", "phase15", args.cell_line)
    device, dev_info = detect_device()
    data_dir = find_data_dir(args.data_dir)
    print(f"[env] device={device} gpu={dev_info['gpu_name']}")

    # ---------------------------------------------------------------- item 1
    d = load_perturbation_data(os.path.join(data_dir, FILES[args.cell_line]), args.cell_line)
    a = d.audit
    print(f"[item 1] {args.cell_line}: targets={a['n_unique_targets']} "
          f"(ensembl-only would give {a['n_unique_targets_by_ensembl_only']}); "
          f"{a['n_targets_with_missing_ensembl']} targets keyed by symbol")
    save_json(os.path.join(out_dir, "audit.json"), a | {"fingerprint": d.fingerprint})

    # ---------------------------------------------------------------- items 3 & 5
    splits = make_target_splits(d.target_key, split_seed=args.split_seed)
    save_splits(splits, os.path.join(out_dir, "splits_v2.json"))
    P = {p: splits[f"{p}_idx"] for p in splits["partitions"]}
    print("[items 3,5] partitions: " + "  ".join(f"{k}={len(v)}" for k, v in P.items())
          + f"   (split_seed={args.split_seed}, model_seed={args.model_seed})")
    print("            'final' is reserved and is "
          + ("SCORED NOW" if args.score_final else "NOT read in this run"))

    # ---------------------------------------------------------------- item 6
    tcol = d.target_col
    fs, feats = F.build_features(d.delta, tcol, P["train"], d.gene_stats, args.n_components)
    report_parts = ["val", "calib", "dev"] + (["final"] if args.score_final else [])
    sig = {p: M.significant_gene_mask(d.delta[P[p]], d.control_delta) for p in report_parts}
    print(f"[item 6] one feature space (dim {feats.shape[1]}) and one significance mask per "
          f"partition, shared by every baseline and model")

    results: dict[str, dict] = {}
    preds: dict[str, dict] = {}
    n_genes = d.delta.shape[1]

    def evaluate(name, by_part):
        preds[name] = by_part
        for p, pr in by_part.items():
            results[f"{name}:{p}"] = M.evaluate(pr, d.delta[P[p]], tcol[P[p]], sig[p])

    fitted = {
        "control_zero": B.ZeroBaseline().fit(),
        "perturbation_mean": B.PerturbationMeanBaseline().fit(d.delta[P["train"]]),
        "ridge_linear": B.RidgeLinearBaseline(alpha=10.0).fit(feats[P["train"]],
                                                              d.delta[P["train"]]),
        "mean_plus_self_knockdown": B.SelfKnockdownBaseline().fit(d.delta[P["train"]],
                                                                  tcol[P["train"]]),
    }
    for name, mdl in fitted.items():
        evaluate(name, {p: mdl.predict(n_targets=len(P[p]), n_genes=n_genes,
                                       feats=feats[P[p]], target_col=tcol[P[p]])
                        for p in report_parts})

    # ---------------------------------------------------------------- item 4
    trained = {}
    for tag, select_on in (("gpc_pds", "pds"), ("gpc_loss", "loss")):
        cfg = TrainConfig(seed=args.model_seed, n_components=args.n_components,
                          select_on=select_on, max_epochs=400, patience=40)
        print(f"[item 4] training {tag} (select_on={select_on})")
        t0 = time.time()
        model, hist, meta = train_model(feats, d.delta, tcol, P["train"], P["val"],
                                        fs.basis, fs.mean_profile, cfg, device=device,
                                        checkpoint_path=os.path.join(out_dir, f"{tag}.pt"),
                                        verbose=False)
        print(f"          best epoch {meta['best_epoch']}, {time.time()-t0:.1f}s")
        trained[tag] = (model, meta)
        evaluate(tag, {p: model.predict_numpy(feats[P[p]], tcol[P[p]], device=device)
                       for p in report_parts})

    sel = E.choose_blend_weight(preds["gpc_pds"]["val"], preds["gpc_loss"]["val"],
                                d.delta[P["val"]], tcol[P["val"]])
    print("[item 4] blend grid, chosen on VALIDATION only:")
    for r in sel["grid"]:
        star = "  <-- chosen" if r["weight_a"] == sel["best_weight_a"] else ""
        print(f"          w_pds={r['weight_a']:.2f}  val PDS={r['pds']:.4f}  "
              f"val MAE={r['mae']:.4f}{star}")
    w = sel["best_weight_a"]
    evaluate(f"blend_{w:.2f}", {p: E.blend(preds["gpc_pds"][p], preds["gpc_loss"][p], w)
                                for p in report_parts})
    for extra in (0.75, 0.50):
        if extra != w:
            evaluate(f"blend_{extra:.2f}",
                     {p: E.blend(preds["gpc_pds"][p], preds["gpc_loss"][p], extra)
                      for p in report_parts})

    # ---------------------------------------------------------------- item 2
    excl = {}
    for mode in ("panel", "per_row", "none"):
        excl[mode] = {n: M.perturbation_discrimination_score(
            preds[n]["dev"], d.delta[P["dev"]], tcol[P["dev"]], exclusion=mode)["pds"]
            for n in ("perturbation_mean", "ridge_linear", "gpc_pds")}
    print("[item 2] PDS by exclusion convention (dev split):")
    for n in ("perturbation_mean", "ridge_linear", "gpc_pds"):
        print(f"          {n:20s} panel={excl['panel'][n]:.4f}  "
              f"per_row={excl['per_row'][n]:.4f}  none={excl['none'][n]:.4f}")

    # ---------------------------------------------------------------- report
    order = ["control_zero", "perturbation_mean", "mean_plus_self_knockdown",
             "ridge_linear", "gpc_loss", "gpc_pds"] + \
            sorted(n for n in preds if n.startswith("blend_"))
    for p in report_parts:
        print(f"\n=== {p.upper()} ({len(P[p])} held-out target genes) ===")
        hdr = f"{'predictor':26s} {'PDS':>7s} {'MAE':>8s} {'DES*':>7s} {'dPears*':>8s} {'disp':>6s}"
        print(hdr); print("-" * len(hdr))
        for n in order:
            r = results[f"{n}:{p}"]
            print(f"{n:26s} {r['pds_cosine']:7.4f} {r['mae']:8.4f} {r['des_surrogate']:7.4f} "
                  f"{r['delta_pearson_degs']:8.4f} {r['dispersion_ratio']:6.3f}")

    best_name = f"blend_{w:.2f}" if w not in (1.0,) else "gpc_pds"
    gates = {}
    for p in ("dev",) + (("final",) if args.score_final else ()):
        m, pm, rl = (results[f"{k}:{p}"] for k in (best_name, "perturbation_mean", "ridge_linear"))
        gates[p] = {
            "predictor": best_name,
            "beats_perturbation_mean_on_pds": bool(m["pds_cosine"] > pm["pds_cosine"]),
            "beats_ridge_on_pds": bool(m["pds_cosine"] > rl["pds_cosine"]),
            "beats_ridge_on_mae": bool(m["mae"] < rl["mae"]),
            "not_collapsed": bool(m["dispersion_ratio"] > 0.10),
            "pds": m["pds_cosine"], "pds_mean": pm["pds_cosine"], "pds_ridge": rl["pds_cosine"],
            "mae": m["mae"], "mae_ridge": rl["mae"],
        }
        print(f"\n==== STAGE 1 GATES on {p.upper()} ({best_name}) ====")
        for k, v in gates[p].items():
            if isinstance(v, bool):
                print(f"  [{'PASS' if v else 'FAIL'}] {k}")

    save_json(os.path.join(out_dir, "metrics.json"), {
        "results": results, "blend_selection": sel, "exclusion_comparison": excl,
        "gates": gates, "audit": a, "dataset_fingerprint": d.fingerprint,
        "split_seed": args.split_seed, "model_seed": args.model_seed,
        "partitions": {k: len(v) for k, v in P.items()},
        "scored_final": bool(args.score_final), "env": dev_info,
        "member_meta": {k: v[1] for k, v in trained.items()},
    })
    np.savez_compressed(os.path.join(out_dir, "predictions_dev.npz"),
                        **{n: preds[n]["dev"] for n in preds},
                        true=d.delta[P["dev"]], target_col=tcol[P["dev"]],
                        target_symbol=d.target_symbol[P["dev"]])
    np.savez_compressed(os.path.join(out_dir, "feature_space_v2.npz"),
                        basis=fs.basis, mean_profile=fs.mean_profile, mu=fs.mu,
                        sigma=fs.sigma, feature_names=np.array(fs.feature_names))
    print(f"\nsaved -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
