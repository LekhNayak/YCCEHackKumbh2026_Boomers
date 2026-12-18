"""Calibrate the significance scale instead of loosening alpha.

Script 25 showed that loosening the Benjamini-Hochberg level from 0.05 raises all three of
the call-count-bounded members, by +0.131 (K562) and +0.170 (RPE1) on their sum. But
"submit p-values computed at alpha 0.7" is not a defensible thing to report: `cell_eval2`
thresholds OUR `p_adj` column at 0.05, so inflating the call count that way means reporting
significance the stated null does not support.

There is a reason we under-call, and fixing the reason is defensible where moving the
threshold is not. The z-score we report is

    z = |pred - control_mean| / sd(control)

The denominator is right -- it is the control noise floor, which is what "different from
control" means. The NUMERATOR is the problem: the prediction is a smoother, so it is
systematically under-dispersed. Measured on the shipped model, the dispersion ratio is 2.47
(K562) and 1.20 (RPE1) against a truth of 3.69 and 1.84. Our z-scores are therefore smaller
than the truth's by roughly that deficit, and a fixed alpha applied to shrunken z-scores
calls fewer genes -- not because the model disagrees about which genes moved, but because
it is systematically unsure about all of them at once.

So: estimate a single scalar `c` that puts the predicted z-scores on the same scale as the
observed ones, and keep alpha at 0.05.

    c = (the factor that makes the predicted call count match the observed call count)

fitted on `calib` -- the partition reserved for exactly this kind of post-hoc calibration --
by bisection on one number, and then frozen. `dev` is never looked at while fitting. This
is a per-line constant, not a per-gene or per-target quantity, so by the principle
established in script 24 it moves every row identically and cannot disturb a rank metric;
and it touches only the significance table, so PDS and MAE are unchanged by construction.

Reported against both the current alpha = 0.05 and the alpha sweep's argmax, so the cost of
choosing the principled rule over the tuned one is visible rather than hidden.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vcnext import compat                                      # noqa: E402,F401
from vcnext.serve import build_vcnext_model                    # noqa: E402

_m = __import__("importlib").import_module("25_calling_rule")
bh_mask, de_members, SEEDS, ALPHA = _m.bh_mask, _m.de_members, _m.SEEDS, 0.05
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs",
                   "significance_calibration.json")


def fit_scale(zp_cal, zr_cal, alpha=ALPHA, lo=1.0, hi=8.0, iters=40):
    """Smallest-error scalar `c` making the predicted call count match the observed one.

    Monotone in `c`, so bisection is exact to machine tolerance. Fitted on calib rows only.
    """
    target = float(bh_mask(zr_cal, alpha).sum(1).mean())
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if float(bh_mask(zp_cal * mid, alpha).sum(1).mean()) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi), target


def main():
    out = {"seeds": list(SEEDS), "alpha": ALPHA, "lines": {}}
    for line in ("K562", "RPE1"):
        print(f"\n{'#'*78}\n### {line}\n{'#'*78}", flush=True)
        rows = []
        for sd in SEEDS:
            model, ctx = build_vcnext_model(line, split_seed=sd, fit_uncertainty=False)
            d, sp = ctx["data"], ctx["splits"]
            cal = np.asarray(sp["calib_idx"], dtype=np.int64)
            dev = np.asarray(sp["dev_idx"], dtype=np.int64)
            centre = d.control_delta.mean(0)
            s = d.control_delta.std(0, ddof=1)
            s = np.where(s > 1e-8, s, np.median(s[s > 1e-8]))

            zp_cal = np.abs((model.predict(cal) - centre) / s)
            zr_cal = np.abs((d.delta[cal] - centre) / s)
            c, target = fit_scale(zp_cal, zr_cal)

            pred, real = model.predict(dev), d.delta[dev]
            cols = d.target_col[dev]
            zp = np.abs((pred - centre) / s)
            rmask = bh_mask(np.abs((real - centre) / s), ALPHA)
            base = de_members(bh_mask(zp, ALPHA), rmask, pred, real, cols)
            cal_ = de_members(bh_mask(zp * c, ALPHA), rmask, pred, real, cols)
            rows.append({"split_seed": sd, "c": round(float(c), 4),
                         "calib_target_calls": round(target, 1),
                         "base": dict(zip(("jaccard", "fidelity", "reach", "n_pred"), base)),
                         "calibrated": dict(zip(("jaccard", "fidelity", "reach", "n_pred"),
                                                cal_)),
                         "real_calls": float(rmask.sum(1).mean())})
            b, k = rows[-1]["base"], rows[-1]["calibrated"]
            print(f"  seed {sd}  c={c:.3f}  calls {b['n_pred']:.0f} -> {k['n_pred']:.0f} "
                  f"(real {rows[-1]['real_calls']:.0f})   sum3 "
                  f"{b['jaccard']+b['fidelity']+b['reach']:.5f} -> "
                  f"{k['jaccard']+k['fidelity']+k['reach']:.5f}", flush=True)

        def avg(which, key):
            return float(np.mean([r[which][key] for r in rows]))
        summary = {"c_mean": round(float(np.mean([r["c"] for r in rows])), 4),
                   "c_sd": round(float(np.std([r["c"] for r in rows], ddof=1)), 4),
                   "real_calls": round(float(np.mean([r["real_calls"] for r in rows])), 1)}
        for which in ("base", "calibrated"):
            summary[which] = {k: round(avg(which, k), 5)
                              for k in ("jaccard", "fidelity", "reach", "n_pred")}
            summary[which]["sum3"] = round(sum(avg(which, k) for k in
                                               ("jaccard", "fidelity", "reach")), 5)
        summary["improved_on_all_three_seeds"] = int(sum(
            all(r["calibrated"][k] > r["base"][k] for k in ("jaccard", "fidelity", "reach"))
            for r in rows))
        print(f"\n  c = {summary['c_mean']} +/- {summary['c_sd']}   "
              f"calls {summary['base']['n_pred']:.0f} -> {summary['calibrated']['n_pred']:.0f} "
              f"(real {summary['real_calls']:.0f})")
        print(f"  {'':<12}{'jaccard':>10}{'fidelity':>10}{'reach':>9}{'sum of 3':>10}")
        for which in ("base", "calibrated"):
            v = summary[which]
            print(f"  {which:<12}{v['jaccard']:>10.5f}{v['fidelity']:>10.5f}"
                  f"{v['reach']:>9.5f}{v['sum3']:>10.5f}")
        print(f"  all three up on {summary['improved_on_all_three_seeds']}/5 seeds; "
              f"delta sum {summary['calibrated']['sum3'] - summary['base']['sum3']:+.5f}")
        out["lines"][line] = {"summary": summary, "rows": rows}

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {os.path.relpath(OUT)}")


if __name__ == "__main__":
    main()
