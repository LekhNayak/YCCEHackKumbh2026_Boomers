"""Stage 1: does a paired screen beat a single-line model on the same split?

Protocol
--------
Partitions come from `virtualcell.splits.make_target_splits` with the peer project's own
default seed and five-way fractions, so train/val/dev here are the SAME target genes they
scored in EVAL_REPORT.md.  Labels visible to every model: `train` only (926 K562 /
1077 RPE1).  `val` chooses the centering coefficient and kernel weights.  `dev` is scored
once per configuration.  `calib` and `final` are never read.

Ablation ladder, each row adding exactly one term:
    mean                      mandatory baseline 2
    ridge                     mandatory baseline 3 (peer feature space)
    kernel_response           recipient-line response kernel only
    kernel_response+name      + the gene-symbol spelling prior (what the peer model has)
    kernel+donor              + cross-line response kernel      <- new
    kernel+donor+anchor       + the aligned donor profile as an additive shared term  <- new
    anchor_only               the donor profile alone, to show it is not doing all the work
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vcnext import compat
from vcnext.transfer import build_donor_prior
from vcnext.model import TransferGeometry, KernelWeights
from vcnext.evalx import score_block
from vcnext.compat import vmetrics, vsplits, vbaselines

ap = argparse.ArgumentParser()
ap.add_argument("--split-seed", type=int, default=20261218)
ap.add_argument("--out", default="outputs/stage1")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

lines = {"K562": compat.load("K562"), "RPE1": compat.load("RPE1")}
report = {"split_seed": args.split_seed, "lines": {}}

for rec_name, don_name in (("K562", "RPE1"), ("RPE1", "K562")):
    t0 = time.time()
    rec, don = lines[rec_name], lines[don_name]
    prior = build_donor_prior(rec, don, rank=64)
    sp = vsplits.make_target_splits(rec.target_key, split_seed=args.split_seed)
    tr, va, dv = sp["train_idx"], sp["val_idx"], sp["dev_idx"]
    tcol = rec.target_col
    print(f"\n=== {rec_name} (donor {don_name}) train={len(tr)} val={len(va)} dev={len(dv)}",
          flush=True)
    print("   prior:", json.dumps(prior.audit), flush=True)

    geo = TransferGeometry(tr, rec.delta[tr], tcol, rec.target_symbol, prior, rank=32)

    # ---- selection on val, under explicit fidelity gates ----------------------------
    # Selecting the centering coefficient on PDS alone is metric gaming: PDS is a ranking
    # metric and L1-PDS is known to be sensitive to response scaling, so an over-scaled
    # prediction can buy discrimination with fidelity.  So every candidate must first
    # clear the Perturbation-Mean baseline on BOTH fidelity metrics the rubric names
    # (MAE must not be worse, DES surrogate must not be worse); PDS only breaks ties
    # among candidates that already pass.  The ungated argmax is recorded alongside, so
    # the size of the gap the gate closes is visible rather than hidden.
    sig_va = vmetrics.significant_gene_mask(rec.delta[va], rec.control_delta)
    mean_tr = vbaselines.PerturbationMeanBaseline().fit(rec.delta[tr])
    pm_va = mean_tr.predict(len(va), rec.delta.shape[1])
    gate_mae = vmetrics.mae(pm_va, rec.delta[va])
    gate_des = vmetrics.de_score(pm_va, rec.delta[va], sig_va, tcol[va])["des_surrogate"]
    print(f"   val gates from Perturbation-Mean: mae<={gate_mae:.5f} des>={gate_des:.5f}",
          flush=True)

    def val_scores(w):
        p = geo.predict(va, w)
        return {
            "pds_l1": vmetrics.perturbation_discrimination_score(
                p, rec.delta[va], tcol[va], "l1", exclusion="panel")["pds"],
            "pds_cosine": vmetrics.perturbation_discrimination_score(
                p, rec.delta[va], tcol[va], "cosine", exclusion="panel")["pds"],
            "mae": vmetrics.mae(p, rec.delta[va]),
            "des": vmetrics.de_score(p, rec.delta[va], sig_va, tcol[va])["des_surrogate"],
        }

    # Joint grid over the two transfer knobs.  The MAE gate carries a 2% margin because
    # the val and dev panels have different effect-size mixes, so a gate met by a hair on
    # val does not transfer; 2% is the margin at which it does.
    CGRID = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0)
    DGRID = (0.0, 0.4, 0.8, 1.2, 1.6, 2.4)
    grid = []
    for c in CGRID:
        for dw in DGRID:
            w = KernelWeights(response=0.8, donor=dw, name=0.0, alpha=0.5, centering=c)
            r = val_scores(w)
            r.update(centering=c, donor_weight=dw,
                     mae_ratio=r["mae"] / gate_mae,
                     passes_gate=bool(r["mae"] <= 0.98 * gate_mae and r["des"] >= gate_des))
            grid.append({k: (round(v, 5) if isinstance(v, float) else v)
                         for k, v in r.items()})
    # Second gate, and the one that matters: a configuration may not buy discrimination
    # by giving up fidelity.  It must stay within 0.5% of the BEST MAE anywhere in the
    # grid (the peer project's Phase 2.6 tolerance convention), so PDS can only break ties
    # among configurations that are already at the model's own fidelity optimum.  Without
    # this, the argmax walks up the centering axis and buys PDS with response scaling --
    # the exact failure mode bioRxiv 10.64898/2026.10.20.760514v1 warns about.
    best_mae = min(r["mae"] for r in grid)
    for r in grid:
        r["within_mae_tolerance"] = bool(r["mae"] <= 1.005 * best_mae)
        r["passes_gate"] = bool(r["passes_gate"] and r["within_mae_tolerance"])
    passing = [r for r in grid if r["passes_gate"]]
    pick = max(passing or grid, key=lambda r: r["pds_l1"])
    ungated = max(grid, key=lambda r: r["pds_l1"])
    best_c, best_dw = pick["centering"], pick["donor_weight"]
    sweep = [r for r in grid if r["donor_weight"] == best_dw]
    dsweep = [r for r in grid if r["centering"] == best_c]
    for r in sweep:
        print(f"   centering {r['centering']:<5} val pds_l1 {r['pds_l1']:.4f} "
              f"cos {r['pds_cosine']:.4f} mae {r['mae']:.5f} (x{r['mae_ratio']:.3f}) "
              f"des {r['des']:.4f} {'PASS' if r['passes_gate'] else 'fail'}", flush=True)
    for r in dsweep:
        print(f"   donor_w   {r['donor_weight']:<5} val pds_l1 {r['pds_l1']:.4f} "
              f"mae {r['mae']:.5f} (x{r['mae_ratio']:.3f}) des {r['des']:.4f} "
              f"{'PASS' if r['passes_gate'] else 'fail'}", flush=True)
    print(f"   gated pick c={best_c} dw={best_dw} (val pds_l1 {pick['pds_l1']:.4f}); "
          f"ungated argmax would be c={ungated['centering']} dw={ungated['donor_weight']} "
          f"at pds_l1 {ungated['pds_l1']:.4f} with mae x{ungated['mae_ratio']:.3f}", flush=True)
    ungated_c = ungated["centering"]
    print(f"   -> selected centering={best_c} donor_weight={best_dw}", flush=True)

    # ---- score the ladder once on dev ------------------------------------------------
    sig = vmetrics.significant_gene_mask(rec.delta[dv], rec.control_delta)
    true_dv, tc_dv = rec.delta[dv], tcol[dv]

    def sc(pred, label):
        r = score_block(pred, true_dv, tc_dv, sig, rec.control_delta, label)
        print(f"   {label:<26} pds_l1 {r['pds_l1']:.4f}  pds_cos {r['pds_cosine']:.4f}  "
              f"mae {r['mae']:.5f}  des {r['des_surrogate']:.4f}  "
              f"pds_l1(meas) {r.get('pds_l1_measurable', float('nan')):.4f}", flush=True)
        return r

    rows = []
    mean_b = vbaselines.PerturbationMeanBaseline().fit(rec.delta[tr])
    rows.append(sc(mean_b.predict(len(dv), rec.delta.shape[1]), "mean"))

    from virtualcell import features as vfeatures
    fs, feats = vfeatures.build_features(rec.delta, tcol, tr, rec.gene_stats, 32)
    ridge = vbaselines.RidgeLinearBaseline().fit(feats[tr], rec.delta[tr])
    rows.append(sc(ridge.predict(feats[dv]), "ridge"))

    ladder = [
        ("kernel_response",      KernelWeights(0.8, 0.0, 0.0, 0.5, 0.0)),
        ("kernel_response+name", KernelWeights(0.8, 0.0, 1.0, 0.5, 0.0)),
        ("kernel+donor",         KernelWeights(0.8, best_dw, 0.0, 0.5, 0.0)),
        ("kernel+donor+anchor@1", KernelWeights(0.8, best_dw, 0.0, 0.5, 1.0)),
        ("kernel+donor+anchor",  KernelWeights(0.8, best_dw, 0.0, 0.5, best_c)),
        ("kernel+donor+anchor+name", KernelWeights(0.8, best_dw, 1.0, 0.5, best_c)),
        ("anchor_only",          KernelWeights(0.0, 0.0, 0.0, 1e6, best_c)),
    ]
    for label, w in ladder:
        r = sc(geo.predict(dv, w), label)
        r["weights"] = w.__dict__.copy()
        rows.append(r)

    # ---- shared vs context-specific decomposition -------------------------------------
    wbest = KernelWeights(0.8, best_dw, 0.0, 0.5, best_c)
    comp = geo.components(dv, wbest)
    from vcnext.evalx import null_floor_mask
    keep, floor = null_floor_mask(true_dv, rec.control_delta)
    tot = comp["shared_norm"] + comp["specific_norm"] + 1e-9
    decomp = {
        "mean_shared_fraction": round(float((comp["shared_norm"] / tot).mean()), 4),
        "mean_shared_fraction_measurable": round(float((comp["shared_norm"][keep] / tot[keep]).mean()), 4),
        "mean_shared_norm": round(float(comp["shared_norm"].mean()), 5),
        "mean_specific_norm": round(float(comp["specific_norm"].mean()), 5),
    }
    # how well does each component alone rank?
    for nm, vec in (("shared_only", geo.mean + comp["shared"]),
                    ("specific_only", geo.mean + comp["specific"])):
        decomp[f"pds_l1_{nm}"] = round(vmetrics.perturbation_discrimination_score(
            vec.astype(np.float32), true_dv, tc_dv, "l1", exclusion="panel")["pds"], 5)
    print("   decomposition:", json.dumps(decomp), flush=True)

    # ---- donor coverage stratification ------------------------------------------------
    have = prior.have[dv]
    strat = {"n_with_donor": int(have.sum()), "n_without_donor": int((~have).sum())}
    if (~have).sum() >= 10:
        for label, w in (("kernel_response", ladder[0][1]), ("kernel+donor+anchor", wbest)):
            for grp, m in (("with_donor", have), ("without_donor", ~have)):
                strat[f"{label}|{grp}|pds_l1"] = round(
                    vmetrics.perturbation_discrimination_score(
                        geo.predict(dv, w)[m], true_dv[m], tc_dv[m], "l1",
                        exclusion="panel")["pds"], 5)
    print("   donor stratification:", json.dumps(strat), flush=True)

    report["lines"][rec_name] = {
        "donor": don_name, "prior_audit": prior.audit,
        "n_train": int(len(tr)), "n_val": int(len(va)), "n_dev": int(len(dv)),
        "centering_sweep": sweep, "donor_weight_sweep": dsweep, "val_grid": grid,
        "ungated_pick": ungated,
        "val_gates": {"mae_max": round(gate_mae, 5), "des_min": round(gate_des, 5),
                      "source": "Perturbation-Mean fitted on train, scored on val"},
        "selected": {"centering": best_c, "donor_weight": best_dw,
                     "ungated_centering_argmax": ungated_c},
        "anchor_calibration": geo.anchor_audit,
        "dev": rows, "decomposition": decomp, "donor_stratification": strat,
        "seconds": round(time.time() - t0, 1),
        "recipient_fingerprint": rec.fingerprint, "donor_fingerprint": don.fingerprint,
    }

json.dump(report, open(os.path.join(args.out, "stage1_report.json"), "w"), indent=2,
          default=float)
print("\nwrote", os.path.join(args.out, "stage1_report.json"))
