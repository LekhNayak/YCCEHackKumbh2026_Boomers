"""Does the Stage 1 gain replicate across split seeds, or is it one lucky partition?

The configuration is FROZEN at the values validation chose on split seed 20261218
(centering 1.25, donor weight 0.4, name block off) and is NOT re-tuned per seed. Re-tuning
would make each seed its own selection run and the replication meaningless.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vcnext import compat
from vcnext.transfer import build_donor_prior
from vcnext.model import TransferGeometry, KernelWeights
from vcnext.evalx import score_block
from vcnext.compat import vsplits, vmetrics, vbaselines

SEEDS = [20261218, 9137, 777, 31337, 101]
FROZEN = KernelWeights(response=0.8, donor=0.4, name=0.0, alpha=0.5, centering=1.25)
SINGLE = KernelWeights(response=0.8, donor=0.0, name=1.0, alpha=0.5, centering=0.0)
out = {"frozen_config": FROZEN.__dict__,
       "config_selected_on": "split seed 20261218 validation partition only",
       "lines": {}}

for line in ("K562", "RPE1"):
    rec = compat.load(line)
    don = compat.load("RPE1" if line == "K562" else "K562")
    prior = build_donor_prior(rec, don, rank=64)
    tcol = rec.target_col
    rows = []
    for sd in SEEDS:
        sp = vsplits.make_target_splits(rec.target_key, split_seed=sd)
        tr, dv = sp["train_idx"], sp["dev_idx"]
        geo = TransferGeometry(tr, rec.delta[tr], tcol, rec.target_symbol, prior, 32)
        sig = vmetrics.significant_gene_mask(rec.delta[dv], rec.control_delta)
        true, tc = rec.delta[dv], tcol[dv]
        r = {"split_seed": sd, "n_train": int(len(tr)), "n_dev": int(len(dv))}
        mean_p = vbaselines.PerturbationMeanBaseline().fit(rec.delta[tr]) \
            .predict(len(dv), rec.delta.shape[1])
        from virtualcell import features as vfeatures
        fs, feats = vfeatures.build_features(rec.delta, tcol, tr, rec.gene_stats, 32)
        ridge_p = vbaselines.RidgeLinearBaseline().fit(feats[tr], rec.delta[tr]) \
            .predict(feats[dv])
        for nm, p in (("mean", mean_p), ("ridge", ridge_p),
                      ("single_line_kernel", geo.predict(dv, SINGLE)),
                      ("transfer", geo.predict(dv, FROZEN))):
            b = score_block(p, true, tc, sig, rec.control_delta, nm)
            r[nm] = {k: b[k] for k in ("pds_l1", "pds_cosine", "mae", "des_surrogate",
                                       "delta_pearson_degs", "pds_l1_measurable")}
        r["gain_pds_l1_vs_single_line"] = round(
            r["transfer"]["pds_l1"] - r["single_line_kernel"]["pds_l1"], 5)
        r["gain_pds_l1_vs_mean"] = round(r["transfer"]["pds_l1"] - r["mean"]["pds_l1"], 5)
        r["mae_ratio_vs_mean"] = round(r["transfer"]["mae"] / r["mean"]["mae"], 5)
        rows.append(r)
        print(f"{line} seed {sd:<9} transfer pds_l1 {r['transfer']['pds_l1']:.4f}  "
              f"single {r['single_line_kernel']['pds_l1']:.4f}  "
              f"gain {r['gain_pds_l1_vs_single_line']:+.4f}  "
              f"mae {r['transfer']['mae']:.5f} (x{r['mae_ratio_vs_mean']:.3f} of mean)  "
              f"des {r['transfer']['des_surrogate']:.4f} vs {r['mean']['des_surrogate']:.4f}",
              flush=True)
    g = np.array([r["gain_pds_l1_vs_single_line"] for r in rows])
    agg = {
        "n_seeds": len(rows),
        "mean_gain_vs_single_line": round(float(g.mean()), 5),
        "sd_gain_vs_single_line": round(float(g.std(ddof=1)), 5),
        "min_gain": round(float(g.min()), 5), "max_gain": round(float(g.max()), 5),
        "seeds_with_gain": int((g > 0).sum()),
        "beats_mean_on_all_three_metrics_in_n_seeds": int(sum(
            r["transfer"]["pds_l1"] > r["mean"]["pds_l1"]
            and r["transfer"]["mae"] < r["mean"]["mae"]
            and r["transfer"]["des_surrogate"] > r["mean"]["des_surrogate"] for r in rows)),
        "beats_ridge_on_all_three_metrics_in_n_seeds": int(sum(
            r["transfer"]["pds_l1"] > r["ridge"]["pds_l1"]
            and r["transfer"]["mae"] < r["ridge"]["mae"]
            and r["transfer"]["des_surrogate"] > r["ridge"]["des_surrogate"] for r in rows)),
    }
    out["lines"][line] = {"per_seed": rows, "aggregate": agg}
    print(f"{line} AGGREGATE {json.dumps(agg)}\n", flush=True)

os.makedirs("outputs", exist_ok=True)
json.dump(out, open("outputs/stage1_seeds.json", "w"), indent=2, default=float)
print("wrote outputs/stage1_seeds.json")
