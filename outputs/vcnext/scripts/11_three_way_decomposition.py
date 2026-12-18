"""Where does the paired screen have to live -- the predictor, or the policy?

Three arms, identical in every other respect (same starts, same oracle, same schedule):

  full          donor-informed predictor + donor-informed policy      outputs/stage2
  model_single  SINGLE-LINE predictor    + donor-informed policy      outputs/stage2_modelsingle
  donor_free    SINGLE-LINE predictor    + no donor anywhere          outputs/stage2_donorfree

`full` vs `model_single` isolates the predictor's share of the acquisition gain.
`model_single` vs `donor_free` isolates the policy's share.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

ARMS = {"full": "outputs/stage2", "model_single": "outputs/stage2_modelsingle",
        "donor_free": "outputs/stage2_donorfree",
        "within_line_volatility": "outputs/stage2_volatility"}
OUT = {}

for line in ("K562", "RPE1"):
    OUT[line] = {}
    print(f"\n================ {line}")
    for arm, d in ARMS.items():
        path = os.path.join(d, f"{line}.json")
        if not os.path.exists(path):
            print(f"  {arm:<13} (no runs)")
            continue
        blob = json.load(open(path))
        runs = blob["runs"] if isinstance(blob, dict) and "runs" in blob else blob
        # sanity: the arm is what it says it is
        flags = {"donor_free": blob.get("donor_free"), "model_single": blob.get("model_single"),
                 "donor_w": blob.get("weights", {}).get("donor"),
                 "centering": blob.get("weights", {}).get("centering"),
                 "prior_blanked": blob.get("prior_audit", {}).get("blanked", False)}
        if arm == "model_single":
            assert flags["model_single"] and not flags["donor_free"], flags
            assert flags["donor_w"] == 0.0 and flags["centering"] == 0.0, flags
            assert not flags["prior_blanked"], "policy must still see the paired screen"
        if arm in ("donor_free", "within_line_volatility"):
            assert flags["donor_free"] and flags["prior_blanked"], flags
        if arm == "full":
            assert not blob.get("donor_free") and not blob.get("model_single"), flags
            assert flags["donor_w"] == 0.4, flags

        by_start = {}
        for r in runs:
            by_start.setdefault(r["start_seed"], []).append(r)
        res, levels = {}, []
        for st, rs in by_start.items():
            rnd = [x["alc_auc_pds_l1"] for x in rs if x["policy"] == "random"]
            if len(rnd) < 2:
                continue
            m, sd = float(np.mean(rnd)), float(np.std(rnd, ddof=1))
            levels.append(m)
            for x in rs:
                if x["policy"] == "random":
                    continue
                res.setdefault(x["policy"], []).append(
                    {"delta": x["alc_auc_pds_l1"] - m, "sd": sd,
                     "clears": x["alc_auc_pds_l1"] - m > sd,
                     "meas": x["mean_batch_measurable_frac"]})
        arm_out = {"random_level": round(float(np.mean(levels)), 5), "policies": {}}
        print(f"  --- {arm}   random ALC level {np.mean(levels):.5f}")
        for pol, rows in sorted(res.items()):
            md = float(np.mean([r["delta"] for r in rows]))
            arm_out["policies"][pol] = {
                "mean_delta": round(md, 5),
                "clears": f"{sum(r['clears'] for r in rows)}/{len(rows)}",
                "per_start_sd_multiple": [round(r["delta"] / r["sd"], 1) for r in rows],
                "batch_measurable": round(float(np.mean([r["meas"] for r in rows])), 3)}
            a = arm_out["policies"][pol]
            print(f"      {pol:<16} {md:+.5f}  clears {a['clears']}  "
                  f"sd-multiples {a['per_start_sd_multiple']}  "
                  f"batch_meas {a['batch_measurable']}")
        OUT[line][arm] = arm_out

    f, m, d = (OUT[line].get(a, {}) for a in ("full", "model_single", "donor_free"))
    if f and m:
        gf = f["policies"].get("donor_strength", {}).get("mean_delta")
        gm = m["policies"].get("donor_strength", {}).get("mean_delta")
        print(f"\n  >> donor_strength gain: predictor WITH paired screen {gf:+.5f}"
              f"  ->  predictor WITHOUT {gm:+.5f}   ({100 * gm / gf:.0f}% retained)")
        print(f"  >> random ALC level: {f['random_level']:.5f} -> {m['random_level']:.5f}"
              f"   (level cost of removing it from the predictor: "
              f"{m['random_level'] - f['random_level']:+.5f})")
        OUT[line]["summary"] = {
            "acquisition_gain_with_donor_predictor": gf,
            "acquisition_gain_with_single_line_predictor": gm,
            "fraction_of_acquisition_gain_retained": round(gm / gf, 3),
            "level_cost_of_single_line_predictor": round(m["random_level"] - f["random_level"], 5)}

os.makedirs("outputs", exist_ok=True)
json.dump(OUT, open("outputs/three_way_decomposition.json", "w"), indent=2)
print("\nwrote outputs/three_way_decomposition.json")
