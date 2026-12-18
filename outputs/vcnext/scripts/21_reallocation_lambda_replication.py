"""Find the per-gene reallocation that clears the mandatory gates on ALL FIVE split seeds.

`scripts/20_reallocation_replication.py` tested the configuration selected on seed 20261218
and it does not ship: K562 `gene_var` lam=3 clears all three gates on 2/5 seeds and RPE1
`gene_abs_fixed` lam=1 on 3/5. What DID replicate is the effect -- both beat the shipped
global gain on PDS-L1 on 5/5 seeds, by +0.0171 and +0.0121 -- so the mechanism is sound and
only the aggressiveness was fitted to one partition.

This applies the procedure that produced the shipped gain: sweep the shrinkage across every
seed and take the HIGHEST value that clears PDS-L1, MAE and DE-direction against
Perturbation-Mean on all five dev panels, rather than the per-seed argmax.

Two honest notes about what this does.

  * It uses `dev` to choose one scalar per line. That is the same latitude `scripts/16` took
    for the deviation gain, and it is why `final` is never read -- the project keeps one
    partition that no selection of any kind has touched. It is recorded here rather than
    buried.
  * It reports PDS-COSINE as well as PDS-L1. `cell_eval2` 0.22.0's `vcc2026` profile scores
    `pds_cosine`, and on RPE1 the lam=1 configuration improved L1 while moving cosine
    -0.00095 -- a trade in the wrong direction on the metric that is actually scored. A
    configuration that wins L1 and loses cosine is not an improvement, so both are gated.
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
Reallocator, KEYS, SEEDS, ARMS = _m.Reallocator, _m.KEYS, _m.SEEDS, _m.ARMS
LAMBDAS = (np.inf, 100.0, 30.0, 10.0, 5.0, 3.0)      # >=3: milder than what failed


def main():
    out = {"seeds": SEEDS, "arms": list(ARMS),
           "lambdas": [None if not np.isfinite(l) else l for l in LAMBDAS],
           "rule": "highest aggressiveness (lowest lam) clearing PDS-L1, MAE and "
                   "DE-direction vs Perturbation-Mean on 5/5 dev panels, AND beating the "
                   "shipped global gain on both PDS-L1 and PDS-cosine on 5/5",
           "lines": {}}

    for line in ("K562", "RPE1"):
        g0 = GAIN[line]
        print(f"\n{'#'*78}\n### {line}  (degenerate = shipped global gain {g0})\n{'#'*78}",
              flush=True)
        acc = {(a, (None if not np.isfinite(l) else l)): [] for a in ARMS for l in LAMBDAS}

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
            deg, _ = ev.score(R.apply(praw, dev, arm=ARMS[0], lam=np.inf))

            for arm in ARMS:
                for lam in LAMBDAS:
                    key = (arm, None if not np.isfinite(lam) else lam)
                    s, _ = ev.score(R.apply(praw, dev, arm=arm, lam=lam))
                    acc[key].append({
                        "split_seed": sd,
                        "pds_l1": float(s["pds_l1"]),
                        "pds_cosine": float(s["pds_cosine"]),
                        "calls": float(s["mean_pred_calls"]),
                        "overlap": float(s["des_overlap_proxy"]),
                        "all_three": bool(s["pds_l1"] > gates["pds_l1"]
                                          and s["mae"] < gates["mae"]
                                          and s["direction_at_de_proxy"] > gates["dir"]),
                        "dir_margin": float(s["direction_at_de_proxy"] - gates["dir"]),
                        "mae_margin": float(gates["mae"] - s["mae"]),
                        "d_pds_l1": float(s["pds_l1"] - deg["pds_l1"]),
                        "d_pds_cos": float(s["pds_cosine"] - deg["pds_cosine"]),
                        "d_calls": float(s["mean_pred_calls"] - deg["mean_pred_calls"]),
                        "d_overlap": float(s["des_overlap_proxy"]
                                           - deg["des_overlap_proxy"]),
                    })
            print(f"  seed {sd} scored", flush=True)

        rows = []
        for (arm, lam), rs in acc.items():
            n = len(rs)
            rows.append({
                "arm": arm, "lam": lam, "is_degenerate": lam is None,
                "seeds_all_three": int(sum(r["all_three"] for r in rs)),
                "seeds_beat_l1": int(sum(r["d_pds_l1"] > 0 for r in rs)),
                "seeds_beat_cos": int(sum(r["d_pds_cos"] > 0 for r in rs)),
                "d_pds_l1_mean": round(float(np.mean([r["d_pds_l1"] for r in rs])), 5),
                "d_pds_cos_mean": round(float(np.mean([r["d_pds_cos"] for r in rs])), 5),
                "d_calls_mean": round(float(np.mean([r["d_calls"] for r in rs])), 1),
                "d_overlap_mean": round(float(np.mean([r["d_overlap"] for r in rs])), 5),
                "dir_margin_min": round(float(min(r["dir_margin"] for r in rs)), 5),
                "mae_margin_min": round(float(min(r["mae_margin"] for r in rs)), 5),
                "n_seeds": n,
            })
            rows[-1]["eligible"] = bool(
                rows[-1]["seeds_all_three"] == n and rows[-1]["seeds_beat_l1"] == n
                and rows[-1]["seeds_beat_cos"] == n and not rows[-1]["is_degenerate"])

        rows.sort(key=lambda r: (r["arm"], 1e9 if r["lam"] is None else -r["lam"]))
        print(f"\n  {'arm':<16}{'lam':>6}{'all3':>7}{'L1':>5}{'cos':>5}"
              f"{'dPDS-L1':>10}{'dPDS-cos':>10}{'dcalls':>9}{'dovlp':>9}"
              f"{'dirmin':>9}{'maemin':>9}  elig")
        for r in rows:
            print(f"  {r['arm']:<16}{str(r['lam']):>6}{r['seeds_all_three']:>5}/5"
                  f"{r['seeds_beat_l1']:>4}{r['seeds_beat_cos']:>5}"
                  f"{r['d_pds_l1_mean']:>+10.5f}{r['d_pds_cos_mean']:>+10.5f}"
                  f"{r['d_calls_mean']:>+9.1f}{r['d_overlap_mean']:>+9.5f}"
                  f"{r['dir_margin_min']:>+9.5f}{r['mae_margin_min']:>+9.5f}"
                  f"  {'YES' if r['eligible'] else '-'}")

        elig = [r for r in rows if r["eligible"]]
        pick = max(elig, key=lambda r: r["d_pds_l1_mean"]) if elig else None
        if pick:
            print(f"\n  >> ELIGIBLE WINNER: {pick['arm']} lam {pick['lam']}  "
                  f"dPDS-L1 {pick['d_pds_l1_mean']:+.5f}  "
                  f"dPDS-cos {pick['d_pds_cos_mean']:+.5f}  "
                  f"dcalls {pick['d_calls_mean']:+.1f}  "
                  f"dovlp {pick['d_overlap_mean']:+.5f}")
        else:
            print("\n  >> NOTHING ELIGIBLE: no arm/lam clears 5/5 on all three gates while "
                  "beating the shipped gain on BOTH PDS variants. The shipped global gain "
                  "stands.")
        out["lines"][line] = {"g0": g0, "rows": rows, "winner": pick,
                              "per_config": {f"{a}|{l}": v for (a, l), v in acc.items()}}

    os.makedirs("outputs", exist_ok=True)
    json.dump(out, open("outputs/reallocation_lambda_replication.json", "w"),
              indent=2, default=float)
    print("\nwrote outputs/reallocation_lambda_replication.json")


if __name__ == "__main__":
    main()
