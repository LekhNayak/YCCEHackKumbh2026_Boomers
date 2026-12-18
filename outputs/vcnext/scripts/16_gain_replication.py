"""Does the deviation gain survive the split seed, or did seed 20261218 pick it?

Script 15 selected a gain per line on ONE partition (20261218) under the full gate on `val`.
That is a selection run, and a selection run cannot also be its own validation.  Two separate
questions remain, and they are not the same question:

  (a) STABILITY OF THE RULE.  Re-run the identical selection rule on each split seed.  Does it
      keep choosing the same gain?  If the choice swings between 1.1 and 2.0 across seeds the
      rule is fitting partition noise and no single number should be frozen.

  (b) OUT-OF-SAMPLE SAFETY OF THE FROZEN NUMBER.  Freeze the gain at what seed 20261218 chose
      and ask, on every seed's DEV panel (never used to pick it), whether the model still beats
      Perturbation-Mean on PDS-L1, MAE and the DE-direction surrogate simultaneously.  Those
      three are the handbook's mandatory-baseline requirement.  A gain that wins PDS on average
      but drops DE-direction under baseline on 2 of 5 seeds is not safe to take on stage.

(b) is the one that matters.  RPE1's dev DE-direction margin at gain 1.3 on the selection seed
is +0.0040, which is thin enough that a single seed of noise could cross it.

Everything else is frozen at the configuration validation chose on seed 20261218 and is NOT
re-tuned per seed.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vcnext import compat                                     # noqa: E402
from vcnext.serve import build_vcnext_model                   # noqa: E402

SEEDS = [20261218, 9137, 777, 31337, 101]
GAINS = (1.0, 1.1, 1.2, 1.25, 1.3, 1.4, 1.55, 1.7, 1.85, 2.0)
FROZEN = {"K562": 1.55, "RPE1": 1.3}          # what seed 20261218 chose under the full gate
KEYS = ("pds_l1", "pds_cosine", "mae", "direction_at_de_proxy",
        "des_overlap_proxy", "delta_pearson_degs_proxy", "dispersion_ratio",
        "mean_pred_calls")

out = {"seeds": SEEDS, "gains": list(GAINS), "frozen_gain": FROZEN,
       "selection_rule": "argmax val pds_l1 s.t. val mae <= mean val mae "
                         "and val direction_at_de_proxy >= mean val direction",
       "lines": {}}

for line in ("K562", "RPE1"):
    print(f"\n{'#'*70}\n### {line}   frozen gain {FROZEN[line]}\n{'#'*70}", flush=True)
    per_seed = []
    for sd in SEEDS:
        model, ctx = build_vcnext_model(line, split_seed=sd, fit_uncertainty=False,
                                        gain=1.0)     # sweep from the RAW model
        d, sp, geo = ctx["data"], ctx["splits"], ctx["geometry"]
        from virtualcell.phase27.evaluator import ControlNull, Evaluator

        def panel_for(idx):
            return Evaluator(d.target_key[idx], d.gene_ensg, d.target_col[idx],
                             d.delta[idx], ControlNull(d.control_delta))

        val = np.asarray(sp["val_idx"], dtype=np.int64)
        dev = np.asarray(sp["dev_idx"], dtype=np.int64)
        ev_val, ev_dev = panel_for(val), panel_for(dev)
        pv, pdv = model.predict(val), model.predict(dev)

        def apply_gain(pred, idx, g):
            x = geo.mean + (pred - geo.mean) * g
            good = d.target_col[idx] >= 0
            x[good, d.target_col[idx][good]] = geo.dip
            return x.astype(np.float32)

        nG = len(d.gene_ensg)
        bv, _ = ev_val.score(np.broadcast_to(geo.mean, (len(val), nG)).copy())
        bd, _ = ev_dev.score(np.broadcast_to(geo.mean, (len(dev), nG)).copy())
        gv_mae, gv_dir = float(bv["mae"]), float(bv["direction_at_de_proxy"])
        gd = {"pds_l1": float(bd["pds_l1"]), "mae": float(bd["mae"]),
              "direction_at_de_proxy": float(bd["direction_at_de_proxy"])}

        rows = []
        for g in GAINS:
            sv, _ = ev_val.score(apply_gain(pv, val, g))
            sdv, _ = ev_dev.score(apply_gain(pdv, dev, g))
            ok_mae, ok_dir = sv["mae"] <= gv_mae, sv["direction_at_de_proxy"] >= gv_dir
            rows.append({
                "gain": g,
                "val_pds_l1": float(sv["pds_l1"]), "val_mae": float(sv["mae"]),
                "val_direction": float(sv["direction_at_de_proxy"]),
                "val_passes": bool(ok_mae and ok_dir),
                "dev": {k: float(sdv[k]) for k in KEYS},
                # the mandatory-baseline test, on the panel that did not choose the gain
                "dev_beats_mean_pds": bool(sdv["pds_l1"] > gd["pds_l1"]),
                "dev_beats_mean_mae": bool(sdv["mae"] < gd["mae"]),
                "dev_beats_mean_dir": bool(
                    sdv["direction_at_de_proxy"] > gd["direction_at_de_proxy"]),
                "dev_dir_margin": float(
                    sdv["direction_at_de_proxy"] - gd["direction_at_de_proxy"]),
                "dev_mae_margin": float(gd["mae"] - sdv["mae"]),
            })
            rows[-1]["dev_all_three"] = bool(rows[-1]["dev_beats_mean_pds"]
                                             and rows[-1]["dev_beats_mean_mae"]
                                             and rows[-1]["dev_beats_mean_dir"])

        passing = [r for r in rows if r["val_passes"]]
        chosen = max(passing or rows, key=lambda r: r["val_pds_l1"])["gain"]
        fr = next(r for r in rows if r["gain"] == FROZEN[line])
        per_seed.append({"split_seed": sd, "n_val": int(len(val)), "n_dev": int(len(dev)),
                         "dev_mean_baseline": gd, "rule_would_choose": chosen,
                         "frozen": fr, "rows": rows})
        print(f"  seed {sd:<9} rule->{chosen:<5} | frozen {FROZEN[line]}: "
              f"dev pds_l1 {fr['dev']['pds_l1']:.5f} (mean {gd['pds_l1']:.5f}) "
              f"mae {fr['dev']['mae']:.5f} (+{fr['dev_mae_margin']:.5f}) "
              f"dir {fr['dev']['direction_at_de_proxy']:.5f} "
              f"({fr['dev_dir_margin']:+.5f}) "
              f"[{'ALL THREE' if fr['dev_all_three'] else 'FAIL'}]", flush=True)

    # aggregate for the frozen gain, plus every candidate, so a fallback is defensible
    agg_by_gain = {}
    for g in GAINS:
        rs = [next(r for r in s["rows"] if r["gain"] == g) for s in per_seed]
        dirm = np.array([r["dev_dir_margin"] for r in rs])
        maem = np.array([r["dev_mae_margin"] for r in rs])
        pds = np.array([r["dev"]["pds_l1"] for r in rs])
        agg_by_gain[str(g)] = {
            "dev_pds_l1_mean": round(float(pds.mean()), 5),
            "dev_pds_l1_sd": round(float(pds.std(ddof=1)), 5),
            "seeds_all_three": int(sum(r["dev_all_three"] for r in rs)),
            "seeds_beats_mean_dir": int(sum(r["dev_beats_mean_dir"] for r in rs)),
            "seeds_beats_mean_mae": int(sum(r["dev_beats_mean_mae"] for r in rs)),
            "seeds_beats_mean_pds": int(sum(r["dev_beats_mean_pds"] for r in rs)),
            "dev_dir_margin_mean": round(float(dirm.mean()), 5),
            "dev_dir_margin_min": round(float(dirm.min()), 5),
            "dev_mae_margin_min": round(float(maem.min()), 5),
            "rule_chose_it_in_n_seeds": int(sum(s["rule_would_choose"] == g
                                                for s in per_seed)),
        }
    out["lines"][line] = {"per_seed": per_seed, "by_gain": agg_by_gain}
    f = agg_by_gain[str(FROZEN[line])]
    print(f"  FROZEN {FROZEN[line]}: all-three {f['seeds_all_three']}/5, "
          f"dir margin min {f['dev_dir_margin_min']:+.5f} mean {f['dev_dir_margin_mean']:+.5f}, "
          f"mae margin min {f['dev_mae_margin_min']:+.5f}, "
          f"rule picked it {f['rule_chose_it_in_n_seeds']}/5", flush=True)
    print("  safest gains (all 5 seeds clear all three):",
          [g for g in GAINS if agg_by_gain[str(g)]["seeds_all_three"] == 5], flush=True)

os.makedirs("outputs", exist_ok=True)
json.dump(out, open("outputs/gain_replication.json", "w"), indent=2, default=float)
print("\nwrote outputs/gain_replication.json")
