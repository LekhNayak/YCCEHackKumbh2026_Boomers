"""Does the magnitude head survive the split seed, or did seed 20261218 pick it?

Same two-question structure as `scripts/16_gain_replication.py`, and for the same reason:
`scripts/17_magnitude_head.py` SELECTED an arm and a shrinkage on one partition, and a
selection run cannot also be its own validation.  Gain 1.55 was selected that way and then
failed on seed 777, which is the precedent this script exists to apply.

  (a) Does the head still beat its own DEGENERATE CASE -- the shipped global gain, which the
      family contains exactly at lam = inf -- on every seed's dev panel?  A head that wins on
      the selection seed and ties elsewhere is a tuning artefact, not a model improvement.

  (b) Does it still clear all three mandatory-baseline gates (PDS-L1, MAE, DE-direction
      against Perturbation-Mean) on all five dev panels?  Nothing ships at 4/5.

The head is re-FITTED per seed on that seed's own `calib` partition -- it is a calibration,
so refitting is correct and is not re-tuning.  What is held fixed across seeds is the ARM and
the SHRINKAGE lam, which is what seed 20261218 chose.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vcnext import compat                                      # noqa: E402
from vcnext.serve import build_vcnext_model, GAIN, WEIGHTS     # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from importlib import import_module                            # noqa: E402
_m = import_module("17_magnitude_head")
Head, KEYS, SEEDS = _m.Head, _m.KEYS, _m.SEEDS


def main():
    sel = json.load(open("outputs/magnitude_head.json"))
    out = {"selected_from": "outputs/magnitude_head.json", "seeds": SEEDS, "lines": {}}

    for line in ("K562", "RPE1"):
        pick = sel["lines"][line]["best_gated"]
        arm = pick["arm"]
        lam = np.inf if pick["lam"] is None else float(pick["lam"])
        g0 = GAIN[line]
        print(f"\n{'#'*72}\n### {line}  arm={arm} lam={pick['lam']} "
              f"(degenerate = global gain {g0})\n{'#'*72}", flush=True)

        per_seed = []
        for sd in SEEDS:
            model, ctx = build_vcnext_model(line, split_seed=sd, fit_uncertainty=False,
                                             gain=1.0)
            d, sp, geo, prior = (ctx["data"], ctx["splits"], ctx["geometry"], ctx["prior"])
            from virtualcell.phase27.evaluator import ControlNull, Evaluator
            dev = np.asarray(sp["dev_idx"], dtype=np.int64)
            ev = Evaluator(d.target_key[dev], d.gene_ensg, d.target_col[dev],
                           d.delta[dev], ControlNull(d.control_delta))
            nG = len(d.gene_ensg)
            base, _ = ev.score(np.broadcast_to(geo.mean, (len(dev), nG)).copy())
            gates = {"pds_l1": float(base["pds_l1"]), "mae": float(base["mae"]),
                     "dir": float(base["direction_at_de_proxy"])}

            head = Head(geo, d, prior, np.asarray(sp["calib_idx"], dtype=np.int64), g0)
            praw = geo.predict(dev, WEIGHTS)
            s_head, _ = ev.score(head.apply(praw, dev, lam=lam, arm=arm))
            # the degenerate case, re-derived rather than assumed: arm "gene" at lam=inf
            s_deg, _ = ev.score(head.apply(praw, dev, lam=np.inf, arm="gene"))

            def verdict(s):
                return {"all_three": bool(s["pds_l1"] > gates["pds_l1"]
                                          and s["mae"] < gates["mae"]
                                          and s["direction_at_de_proxy"] > gates["dir"]),
                        "dir_margin": float(s["direction_at_de_proxy"] - gates["dir"]),
                        "mae_margin": float(gates["mae"] - s["mae"])}

            vh, vd = verdict(s_head), verdict(s_deg)
            row = {"split_seed": sd, "gates": gates,
                   "head": {k: float(s_head[k]) for k in KEYS} | vh,
                   "degenerate": {k: float(s_deg[k]) for k in KEYS} | vd,
                   "head_beats_degenerate_pds": bool(s_head["pds_l1"] > s_deg["pds_l1"]),
                   "delta_pds_l1": float(s_head["pds_l1"] - s_deg["pds_l1"]),
                   "delta_calls": float(s_head["mean_pred_calls"]
                                        - s_deg["mean_pred_calls"]),
                   "delta_overlap": float(s_head["des_overlap_proxy"]
                                          - s_deg["des_overlap_proxy"])}
            per_seed.append(row)
            print(f"  seed {sd:<9} head pds {s_head['pds_l1']:.5f} vs deg "
                  f"{s_deg['pds_l1']:.5f} ({row['delta_pds_l1']:+.5f})  "
                  f"calls {s_head['mean_pred_calls']:.0f} vs "
                  f"{s_deg['mean_pred_calls']:.0f} ({row['delta_calls']:+.0f})  "
                  f"overlap {row['delta_overlap']:+.5f}  "
                  f"[{'ALL THREE' if vh['all_three'] else 'GATE FAIL'}]", flush=True)

        dp = np.array([r["delta_pds_l1"] for r in per_seed])
        agg = {
            "seeds_head_beats_degenerate": int(sum(r["head_beats_degenerate_pds"]
                                                   for r in per_seed)),
            "seeds_head_all_three": int(sum(r["head"]["all_three"] for r in per_seed)),
            "seeds_degenerate_all_three": int(sum(r["degenerate"]["all_three"]
                                                  for r in per_seed)),
            "delta_pds_l1_mean": round(float(dp.mean()), 5),
            "delta_pds_l1_sd": round(float(dp.std(ddof=1)), 5),
            "delta_pds_l1_min": round(float(dp.min()), 5),
            "delta_calls_mean": round(float(np.mean([r["delta_calls"]
                                                     for r in per_seed])), 1),
            "delta_overlap_mean": round(float(np.mean([r["delta_overlap"]
                                                       for r in per_seed])), 5),
        }
        agg["ship"] = bool(agg["seeds_head_all_three"] == len(SEEDS)
                           and agg["seeds_head_beats_degenerate"] == len(SEEDS))
        out["lines"][line] = {"arm": arm, "lam": pick["lam"], "g0": g0,
                              "per_seed": per_seed, "aggregate": agg}
        print(f"  AGGREGATE beats-degenerate {agg['seeds_head_beats_degenerate']}/5, "
              f"all-three {agg['seeds_head_all_three']}/5, "
              f"dPDS {agg['delta_pds_l1_mean']:+.5f} (min {agg['delta_pds_l1_min']:+.5f}), "
              f"dcalls {agg['delta_calls_mean']:+.1f}", flush=True)
        print(f"  >> SHIP: {agg['ship']}", flush=True)

    os.makedirs("outputs", exist_ok=True)
    json.dump(out, open("outputs/magnitude_head_replication.json", "w"),
              indent=2, default=float)
    print("\nwrote outputs/magnitude_head_replication.json")


if __name__ == "__main__":
    main()
