"""Phase 1 end-to-end: audit -> features -> splits -> baselines -> GPC-RLR -> metrics.

    python scripts/run_phase1.py --cell-line K562
    python scripts/run_phase1.py --cell-line RPE1 --quick

Writes outputs/<cell_line>/{baselines_v1,model_v1}/ and appends experiments/experiment_registry.csv.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from virtualcell import baselines as B                      # noqa: E402
from virtualcell import features as F                       # noqa: E402
from virtualcell import metrics as M                        # noqa: E402
from virtualcell.data import gene_overlap, load_perturbation_data  # noqa: E402
from virtualcell.splits import (PHASE1_FRACTIONS, check_no_leakage,  # noqa: E402
                                make_target_splits, save_splits)
from virtualcell.train import (TrainConfig, append_registry, calibrate_dispersion,  # noqa: E402
                               detect_device, save_json, train_model)

FILES = {"K562": "K562_essential_normalized_bulk_01.h5ad",
         "RPE1": "rpe1_normalized_bulk_01.h5ad"}


def find_data_dir(explicit: str | None) -> str:
    cands = [explicit] if explicit else []
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
    cands += [here, "/kaggle/working/data"]
    if os.path.isdir("/kaggle/input"):
        cands += [os.path.join("/kaggle/input", d) for d in os.listdir("/kaggle/input")]
        cands += [os.path.join("/kaggle/input", d, "data") for d in os.listdir("/kaggle/input")]
    for c in cands:
        if c and all(os.path.exists(os.path.join(c, f)) for f in FILES.values()):
            return c
    for c in cands:                       # accept a directory holding at least one file
        if c and any(os.path.exists(os.path.join(c, f)) for f in FILES.values()):
            return c
    raise FileNotFoundError(
        "Could not locate the Replogle H5AD files. Looked in: "
        + ", ".join(str(c) for c in cands)
        + "\nRun notebooks/00_environment_and_download_v1.ipynb first, or attach the "
          "Kaggle dataset containing both .h5ad files.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell-line", default="K562", choices=list(FILES))
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--n-components", type=int, default=32)
    ap.add_argument("--quick", action="store_true", help="smoke test: few epochs")
    ap.add_argument("--loss", default="huber", choices=["huber", "mse"])
    ap.add_argument("--select-on", default="pds", choices=["pds", "loss"],
                    help="validation model-selection criterion (see docs/EXPERIMENT_LOG.md)")
    ap.add_argument("--also-audit-other", action="store_true")
    ap.add_argument("--ablate", default=None,
                    choices=["readout_pc", "readout_stats", "baseline_stats"],
                    help="zero one frozen-prior feature block to measure its contribution")
    ap.add_argument("--tag", default="", help="suffix for output dir and run id")
    ap.add_argument("--calibrate", action="store_true",
                    help="fit the dispersion scale on validation after training")
    args = ap.parse_args()

    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    out_dir = args.out_dir or os.path.join(root, "outputs", args.cell_line + args.tag)
    data_dir = find_data_dir(args.data_dir)
    device, dev_info = detect_device()
    print(f"[env] device={device} {dev_info}")
    print(f"[data] directory: {data_dir}")

    # ---------------------------------------------------------------- load + audit
    d = load_perturbation_data(os.path.join(data_dir, FILES[args.cell_line]), args.cell_line)
    print(f"[audit] {args.cell_line}: {d.audit}")
    save_json(os.path.join(out_dir, "audit.json"), d.audit | {"fingerprint": d.fingerprint})

    if args.also_audit_other:
        other = "RPE1" if args.cell_line == "K562" else "K562"
        p = os.path.join(data_dir, FILES[other])
        if os.path.exists(p):
            od = load_perturbation_data(p, other)
            ov = gene_overlap(d, od)
            print(f"[audit] overlap with {other}: {ov}")
            save_json(os.path.join(out_dir, "gene_overlap.json"),
                      {"other": other, **ov, "other_audit": od.audit})

    # ---------------------------------------------------------------- splits
    # Pinned to the Phase 1 three-way layout so Phase 1 results reproduce exactly.
    splits = make_target_splits(d.target_key, split_seed=args.seed,
                                fractions=PHASE1_FRACTIONS)
    check_no_leakage(splits)
    save_splits(splits, os.path.join(out_dir, "splits_v1.json"))
    tr, va, te = splits["train_idx"], splits["val_idx"], splits["test_idx"]
    print(f"[split] train={len(tr)} val={len(va)} test={len(te)} (target genes, disjoint)")

    # ---------------------------------------------------------------- features
    t0 = time.time()
    tcol = d.target_col
    fs, feats = F.build_features(d.delta, tcol, tr, d.gene_stats, args.n_components)
    print(f"[features] dim={feats.shape[1]} ({args.n_components} readout PCs) "
          f"in {time.time()-t0:.1f}s; measured targets {int((tcol>=0).sum())}/{len(tcol)}")

    if args.ablate:
        k, ns = fs.n_components, len(F.READOUT_STAT_NAMES)
        block = {"readout_pc": slice(0, k), "readout_stats": slice(k, k + ns),
                 "baseline_stats": slice(k + ns, k + ns + len(F.BASELINE_NAMES))}[args.ablate]
        feats = feats.copy()
        feats[:, block] = 0.0
        print(f"[ablation] zeroed feature block '{args.ablate}' "
              f"({block.stop - block.start} of {feats.shape[1]} features)")
    np.savez_compressed(os.path.join(out_dir, "feature_space_v1.npz"),
                        basis=fs.basis, mean_profile=fs.mean_profile, mu=fs.mu,
                        sigma=fs.sigma, feature_names=np.array(fs.feature_names),
                        target_ensg=d.target_ensg, gene_ensg=d.gene_ensg,
                        gene_symbol=d.gene_symbol)

    # Significance mask for the DEG metrics, from the non-targeting replicate null.
    sig = {k: M.significant_gene_mask(d.delta[i], d.control_delta)
           for k, i in (("val", va), ("test", te))}
    for k, i in (("val", va), ("test", te)):
        print(f"[deg] {k}: median significant genes/target = "
              f"{int(np.median(sig[k].sum(1)))}")

    # ---------------------------------------------------------------- baselines
    bl_dir = os.path.join(out_dir, "baselines_v1")
    results: dict[str, dict] = {}
    preds: dict[str, dict] = {}
    n_genes = d.delta.shape[1]

    fitted = {
        "control_zero": B.ZeroBaseline().fit(),
        "perturbation_mean": B.PerturbationMeanBaseline().fit(d.delta[tr]),
        "ridge_linear": B.RidgeLinearBaseline(alpha=10.0).fit(feats[tr], d.delta[tr]),
        "mean_plus_self_knockdown": B.SelfKnockdownBaseline().fit(d.delta[tr], tcol[tr]),
    }
    for name, mdl in fitted.items():
        t = time.time()
        for part, idx in (("val", va), ("test", te)):
            p = mdl.predict(n_targets=len(idx), n_genes=n_genes,
                            feats=feats[idx], target_col=tcol[idx])
            preds.setdefault(name, {})[part] = p
            results[f"{name}:{part}"] = M.evaluate(p, d.delta[idx], tcol[idx], sig[part])
        results[f"{name}:val"]["fit_predict_seconds"] = round(time.time() - t, 3)
        print(f"[baseline] {name:26s} val PDS={results[f'{name}:val']['pds_cosine']:.4f} "
              f"MAE={results[f'{name}:val']['mae']:.4f} "
              f"DES*={results[f'{name}:val']['des_surrogate']:.4f}")
    save_json(os.path.join(bl_dir, "metrics.json"),
              {"results": results, "seed": args.seed, "ridge_alpha": 10.0,
               "dataset_fingerprint": d.fingerprint, "device": device})
    np.savez_compressed(os.path.join(bl_dir, "predictions_val.npz"),
                        **{k: v["val"] for k, v in preds.items()},
                        target_ensg=d.target_ensg[va])

    # ---------------------------------------------------------------- model
    cfg = TrainConfig(seed=args.seed, n_components=args.n_components, loss=args.loss,
                      select_on=args.select_on,
                      max_epochs=12 if args.quick else 400,
                      patience=5 if args.quick else 40)
    print(f"[train] {'QUICK PILOT' if args.quick else 'PRIMARY v1'} on {device}")
    model, history, meta = train_model(feats, d.delta, tcol, tr, va, fs.basis,
                                       fs.mean_profile, cfg, device=device,
                                       checkpoint_path=os.path.join(out_dir, "model_v1",
                                                                    "gpc_rlr_v1.pt"))
    print(f"[train] {meta['n_parameters']:,} params, {meta['train_seconds']}s, "
          f"best epoch {meta['best_epoch']}")

    if args.calibrate:
        print("[calibrate] fitting dispersion scale on validation")
        alpha = calibrate_dispersion(model, feats, d.delta, tcol, va, device=device)
        meta["dispersion_alpha"] = alpha
        import torch
        ckpt_path = os.path.join(out_dir, "model_v1", "gpc_rlr_v1.pt")
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ck["state_dict"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        ck["meta"] = meta
        torch.save(ck, ckpt_path)

    t = time.time()
    for part, idx in (("val", va), ("test", te)):
        p = model.predict_numpy(feats[idx], tcol[idx], device=device)
        preds.setdefault("gpc_rlr_v1", {})[part] = p
        results[f"gpc_rlr_v1:{part}"] = M.evaluate(p, d.delta[idx], tcol[idx], sig[part])
    infer_s = time.time() - t
    r = results["gpc_rlr_v1:val"]
    print(f"[model] val PDS={r['pds_cosine']:.4f} MAE={r['mae']:.4f} "
          f"DES*={r['des_surrogate']:.4f} dPearson={r['delta_pearson_degs']:.4f} "
          f"dispersion={r['dispersion_ratio']:.3f}")

    md = os.path.join(out_dir, "model_v1")
    save_json(os.path.join(md, "metrics.json"),
              {"results": results, "meta": meta, "env": dev_info,
               "dataset_fingerprint": d.fingerprint, "split_seed": args.seed,
               "inference_seconds_val_plus_test": round(infer_s, 3)})
    save_json(os.path.join(md, "training_history.json"), history)
    np.savez_compressed(os.path.join(md, "predictions_val.npz"),
                        pred=preds["gpc_rlr_v1"]["val"], true=d.delta[va],
                        target_ensg=d.target_ensg[va], target_symbol=d.target_symbol[va],
                        target_col=tcol[va])
    np.savez_compressed(os.path.join(md, "predictions_test.npz"),
                        pred=preds["gpc_rlr_v1"]["test"], true=d.delta[te],
                        target_ensg=d.target_ensg[te], target_symbol=d.target_symbol[te],
                        target_col=tcol[te])

    for name in list(fitted) + ["gpc_rlr_v1"]:
        rv = results[f"{name}:val"]
        append_registry(os.path.join(root, "experiments", "experiment_registry.csv"), {
            "run_id": (f"{args.cell_line}{args.tag}-{name}-s{args.seed}-{args.loss}"
                       f"-k{args.n_components}-sel_{args.select_on}"
                       + ("-cal" if args.calibrate else "")
                       + (f"-ablate_{args.ablate}" if args.ablate else "")
                       + ("-quick" if args.quick else "")),
            "model": name, "version": "v1", "cell_line": args.cell_line, "seed": args.seed,
            "dataset_fingerprint": d.fingerprint, "split_seed": args.seed,
            "n_train": len(tr), "n_val": len(va),
            "train_loss": round(history[-1]["train_loss"], 6) if name == "gpc_rlr_v1" else "",
            "val_loss": meta["best_val_loss"] if name == "gpc_rlr_v1" else "",
            "pds_cosine": round(rv["pds_cosine"], 5), "mae": round(rv["mae"], 5),
            "des_surrogate": round(rv["des_surrogate"], 5),
            "delta_pearson_degs": round(rv["delta_pearson_degs"], 5),
            "dispersion_ratio": round(rv["dispersion_ratio"], 4),
            "train_seconds": meta["train_seconds"] if name == "gpc_rlr_v1" else 0,
            "n_parameters": meta["n_parameters"] if name == "gpc_rlr_v1" else 0,
            "device": device, "gpu": dev_info["gpu_name"],
            "checkpoint": "outputs/%s/model_v1/gpc_rlr_v1.pt" % args.cell_line
            if name == "gpc_rlr_v1" else "",
        })

    # ---------------------------------------------------------------- verdict
    bm, mm = results["perturbation_mean:val"], results["gpc_rlr_v1:val"]
    rl = results["ridge_linear:val"]
    print("\n==== STAGE 1 GATES (validation, held-out target genes) ====")
    print(f"beats Perturbation-Mean on PDS : {mm['pds_cosine'] > bm['pds_cosine']} "
          f"({mm['pds_cosine']:.4f} vs {bm['pds_cosine']:.4f})")
    print(f"beats Ridge-Linear on PDS      : {mm['pds_cosine'] > rl['pds_cosine']} "
          f"({mm['pds_cosine']:.4f} vs {rl['pds_cosine']:.4f})")
    print(f"beats Ridge-Linear on MAE      : {mm['mae'] < rl['mae']} "
          f"({mm['mae']:.4f} vs {rl['mae']:.4f})")
    print(f"not collapsed to the average   : {mm['dispersion_ratio'] > 0.1} "
          f"(dispersion ratio {mm['dispersion_ratio']:.3f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
