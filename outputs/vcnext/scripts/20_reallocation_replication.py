"""Does the per-gene dispersion reallocation survive the split seed?

`scripts/19_dispersion_reallocation.py` SELECTED an arm and a shrinkage on split seed
20261218's `val` partition. That is a selection run, and this project has already been bitten
once by treating one as a validation: deviation gain 1.55 was selected that way and then
crossed a mandatory gate on seed 777. The same test is applied here.

Two questions, and both must answer yes before anything ships:

  (a) Does the reallocation still beat its own DEGENERATE CASE -- the shipped global gain,
      which the family contains exactly at lam = inf -- on every seed's dev panel?
  (b) Does it still clear all three mandatory-baseline gates (PDS-L1, MAE and DE-direction
      against Perturbation-Mean) on all five dev panels?

The per-gene scales are re-FITTED per seed on that seed's own `calib` partition; refitting a
calibration is correct and is not re-tuning. What is held fixed is the ARM and the SHRINKAGE,
which is what the selection seed chose.

RPE1 is the one to watch: its selected configuration clears the val DE-direction gate by under
0.001, the same constraint that bound the global gain on that line.
"""
from __future__ import annotations

import json
import os
import sys
from importlib import import_module

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vcnext import compat                                      # noqa: E402
from vcnext.serve import build_vcnext_model, GAIN, WEIGHTS     # noqa: E402

_m = import_module("19_dispersion_reallocation")
Reallocator, KEYS, SEEDS = _m.Reallocator, _m.KEYS, _m.SEEDS


def main():
    sel = json.load(open("outputs/dispersion_reallocation.json"))
    out = {"selected_from": "outputs/dispersion_reallocation.json", "seeds": SEEDS,
           "lines": {}}

    for line in ("K562", "RPE1"):
        pick = sel["lines"][line]["best_gated"]
        arm = pick["arm"]
        lam = np.inf if pick["lam"] is None else float(pick["lam"])
        g0 = GAIN[line]
        if pick.get("is_shipped_degenerate"):
            print(f"\n### {line}: selection returned the shipped gain itself; nothing to "
                  f"replicate.")
            out["lines"][line] = {"arm": arm, "lam": pick["lam"], "g0": g0,
                                  "aggregate": {"ship": False,
                                                "reason": "selection chose the degenerate "
                                                          "case"}}
            continue
        print(f"\n{'#'*76}\n### {line}  arm={arm} lam={pick['lam']}  "
              f"(degenerate = global gain {g0})\n{'#'*76}", flush=True)

        per_seed = []
        for sd in SEEDS:
            _, ctx = build_vcnext_model(line, split_seed=sd, fit_uncertainty=False,
                                        gain=1.0)
            d, sp, geo = ctx["data"], ctx["splits"], ctx["geometry"]
            from virtualcell.phase27.evaluator import ControlNull, Evaluator
            dev = np.asarray(sp["dev_idx"], dtype=np.int64)
            ev = Evaluator(d.target_key[dev], d.gene_ensg, d.target_col[dev],
                           d.delta[dev], ControlNull(d.control_delta))
            nG = len(d.gene_ensg)
            base, _ = ev.score(np.broadcast_to(geo.mean, (len(dev), nG)).copy())
            gates = {"pds_l1": float(base["pds_l1"]), "mae": float(base["mae"]),
                     "dir": float(base["direction_at_de_proxy"])}

            R = Reallocator(geo, d, np.asarray(sp["calib_idx"], dtype=np.int64), g0)
            praw = geo.predict(dev, WEIGHTS)
            s_new, _ = ev.score(R.apply(praw, dev, arm=arm, lam=lam))
            s_deg, _ = ev.score(R.apply(praw, dev, arm=arm, lam=np.inf))

            def verdict(s):
                return {"all_three": bool(s["pds_l1"] > gates["pds_l1"]
                                          and s["mae"] < gates["mae"]
                                          and s["direction_at_de_proxy"] > gates["dir"]),
                        "dir_margin": float(s["direction_at_de_proxy"] - gates["dir"]),
                        "mae_margin": float(gates["mae"] - s["mae"])}

            vn, vd = verdict(s_new), verdict(s_deg)
            row = {"split_seed": sd, "gates": gates,
                   "realloc": {k: float(s_new[k]) for k in KEYS} | vn,
                   "degenerate": {k: float(s_deg[k]) for k in KEYS} | vd,
                   "beats_degenerate_pds": bool(s_new["pds_l1"] > s_deg["pds_l1"]),
                   "delta_pds_l1": float(s_new["pds_l1"] - s_deg["pds_l1"]),
                   "delta_pds_cosine": float(s_new["pds_cosine"] - s_deg["pds_cosine"]),
                   "delta_calls": float(s_new["mean_pred_calls"]
                                        - s_deg["mean_pred_calls"]),
                   "delta_overlap": float(s_new["des_overlap_proxy"]
                                          - s_deg["des_overlap_proxy"])}
            per_seed.append(row)
            print(f"  seed {sd:<9} pds {s_new['pds_l1']:.5f} vs {s_deg['pds_l1']:.5f} "
                  f"({row['delta_pds_l1']:+.5f})  calls {s_new['mean_pred_calls']:.0f} vs "
                  f"{s_deg['mean_pred_calls']:.0f}  overlap {row['delta_overlap']:+.5f}  "
                  f"dir {vn['dir_margin']:+.5f} mae {vn['mae_margin']:+.5f}  "
                  f"[{'ALL THREE' if vn['all_three'] else 'GATE FAIL'}]", flush=True)

        dp = np.array([r["delta_pds_l1"] for r in per_seed])
        agg = {
            "seeds_beats_degenerate": int(sum(r["beats_degenerate_pds"] for r in per_seed)),
            "seeds_all_three": int(sum(r["realloc"]["all_three"] for r in per_seed)),
            "seeds_degenerate_all_three": int(sum(r["degenerate"]["all_three"]
                                                  for r in per_seed)),
            "delta_pds_l1_mean": round(float(dp.mean()), 5),
            "delta_pds_l1_sd": round(float(dp.std(ddof=1)), 5),
            "delta_pds_l1_min": round(float(dp.min()), 5),
            "delta_pds_cosine_mean": round(float(np.mean(
                [r["delta_pds_cosine"] for r in per_seed])), 5),
            "delta_calls_mean": round(float(np.mean(
                [r["delta_calls"] for r in per_seed])), 1),
            "delta_overlap_mean": round(float(np.mean(
                [r["delta_overlap"] for r in per_seed])), 5),
            "dir_margin_min": round(float(min(r["realloc"]["dir_margin"]
                                              for r in per_seed)), 5),
            "mae_margin_min": round(float(min(r["realloc"]["mae_margin"]
                                              for r in per_seed)), 5),
        }
        agg["ship"] = bool(agg["seeds_all_three"] == len(SEEDS)
                           and agg["seeds_beats_degenerate"] == len(SEEDS))
        out["lines"][line] = {"arm": arm, "lam": pick["lam"], "g0": g0,
                              "per_seed": per_seed, "aggregate": agg}
        print(f"  AGGREGATE beats-degenerate {agg['seeds_beats_degenerate']}/5, "
              f"all-three {agg['seeds_all_three']}/5, "
              f"dPDS-L1 {agg['delta_pds_l1_mean']:+.5f} "
              f"(min {agg['delta_pds_l1_min']:+.5f}), "
              f"dPDS-cos {agg['delta_pds_cosine_mean']:+.5f}, "
              f"dcalls {agg['delta_calls_mean']:+.1f}, "
              f"doverlap {agg['delta_overlap_mean']:+.5f}", flush=True)
        print(f"  dir margin min {agg['dir_margin_min']:+.5f}, "
              f"mae margin min {agg['mae_margin_min']:+.5f}")
        print(f"  >> SHIP: {agg['ship']}", flush=True)

    os.makedirs("outputs", exist_ok=True)
    json.dump(out, open("outputs/reallocation_replication.json", "w"), indent=2,
              default=float)
    print("\nwrote outputs/reallocation_replication.json")


if __name__ == "__main__":
    main()
