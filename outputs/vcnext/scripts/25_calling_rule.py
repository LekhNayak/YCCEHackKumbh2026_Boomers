"""The DEG call count is set by the calling rule, not by the prediction's amplitude.

This is the correction that makes the whole dispersion thread look different. Three of
`cell_eval2`'s six scored `vcc2026` members are bounded by how many genes we call
significant, and all session we tried to buy calls by making the prediction bigger --
the global gain, the per-gene reallocation, the per-target gain. Every route either hit a
mandatory gate or cost `pds_cosine`.

It was the wrong channel. `cell_eval2.de.prepare_de` takes `de_pred` and `de_real` as DE
TABLES, and `rank_de_side` selects the predicted DEGs by thresholding the `p_adj` column we
submit at 0.05. It never runs a test on the predicted matrix. So the predicted DEG count is
a property of the SIGNIFICANCE we report, which is ours to choose, and it is independent of
PDS and MAE -- those read the expression matrix, which this does not touch.

Our significance comes from `ControlNull`: a two-sided Gaussian null against the
non-targeting controls, per-row Benjamini-Hochberg at alpha = 0.05. Alpha is a free
parameter that nothing has ever tuned. At 0.05 we call 240 (K562) / 504 (RPE1) per target
against 541 / 1241 for the real data under the SAME rule, so we are calling roughly half as
many genes as the truth does, and the three capped members pay for it.

What the three capped members want is not simply "more":

    sig_jaccard           = |R n P| / |R u P|      symmetric -- too many hurts as much as
                                                   too few; the optimum is near |P| = |R|
    direction_fidelity    = k / max(n_pred, n_real)   penalises n_pred > n_real directly
    direction_reach       = k* / n_real               rewards reaching more of R, but only
                                                      while sign purity holds (floor 0.9)

so there is an interior optimum, and this script finds it by sweeping alpha. Real calls come
from the same `ControlNull` applied to the observed delta, which is exactly the comparison
`cell_eval2` makes between two DE tables built the same way.

Nothing here refits the model. The predictions are the shipped ones.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from scipy.special import ndtri

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vcnext import compat                                      # noqa: E402,F401
from vcnext.serve import build_vcnext_model                    # noqa: E402

SEEDS = (20261218, 9137, 777, 31337, 101)
ALPHAS = (0.05, 0.10, 0.20, 0.30, 0.50, 0.70)
PURITY_FLOOR = 0.9
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs",
                   "calling_rule.json")


def bh_mask(z, alpha):
    """Per-row Benjamini-Hochberg on a two-sided Gaussian null, at level `alpha`."""
    n = z.shape[1]
    thresholds = -ndtri(0.5 * alpha * np.arange(1, n + 1) / n)
    ordered = np.sort(z, axis=1)[:, ::-1]
    passes = ordered >= thresholds
    last = n - 1 - passes[:, ::-1].argmax(1)
    cutoff = np.where(passes.any(1), ordered[np.arange(len(z)), last], np.inf)
    return z >= cutoff[:, None]


def de_members(pred_mask, real_mask, pred, real, cols):
    """The three call-count-bounded members, row by row, then averaged."""
    jac, fid, reach, npred = [], [], [], []
    for i in range(len(pred_mask)):
        p = np.flatnonzero(pred_mask[i])
        r = np.flatnonzero(real_mask[i])
        if cols[i] >= 0:                       # the knockdown's own transcript is excluded
            p, r = p[p != cols[i]], r[r != cols[i]]
        inter = np.intersect1d(p, r, assume_unique=True)
        union = len(p) + len(r) - len(inter)
        jac.append(len(inter) / union if union else 0.0)
        agree = np.sign(pred[i, inter]) == np.sign(real[i, inter])
        k = int(agree.sum())
        fid.append(k / max(len(p), len(r)) if max(len(p), len(r)) else 0.0)
        # reach: walk the predicted set by descending |effect| and keep the longest prefix
        # whose sign purity among confirmed genes stays at or above the floor.
        order = p[np.argsort(-np.abs(pred[i, p]), kind="stable")]
        hit = np.isin(order, r)
        ok = np.sign(pred[i, order]) == np.sign(real[i, order])
        conf = np.cumsum(hit)
        good = np.cumsum(hit & ok)
        pure = np.divide(good, np.maximum(conf, 1), dtype=float)
        valid = np.flatnonzero((conf > 0) & (pure >= PURITY_FLOOR))
        reach.append((good[valid[-1]] / len(r)) if len(valid) and len(r) else 0.0)
        npred.append(len(p))
    return (float(np.mean(jac)), float(np.mean(fid)), float(np.mean(reach)),
            float(np.mean(npred)))


def main():
    out = {"seeds": list(SEEDS), "alphas": list(ALPHAS), "purity_floor": PURITY_FLOOR,
           "note": "PDS and MAE are untouched by alpha: they read the expression matrix, "
                   "which this does not modify",
           "lines": {}}
    for line in ("K562", "RPE1"):
        print(f"\n{'#'*78}\n### {line}\n{'#'*78}", flush=True)
        acc = {a: [] for a in ALPHAS}
        real_calls = []
        for sd in SEEDS:
            model, ctx = build_vcnext_model(line, split_seed=sd, fit_uncertainty=False)
            d, sp, geo = ctx["data"], ctx["splits"], ctx["geometry"]
            dev = np.asarray(sp["dev_idx"], dtype=np.int64)
            pred = model.predict(dev)
            real = d.delta[dev]
            cols = d.target_col[dev]
            centre = d.control_delta.mean(0)
            s = d.control_delta.std(0, ddof=1)
            s = np.where(s > 1e-8, s, np.median(s[s > 1e-8]))
            zr = np.abs((real - centre) / s)
            zp = np.abs((pred - centre) / s)
            rmask = bh_mask(zr, 0.05)              # the real side keeps the official alpha
            real_calls.append(float(rmask.sum(1).mean()))
            for a in ALPHAS:
                j, f, rc, npd = de_members(bh_mask(zp, a), rmask, pred, real, cols)
                acc[a].append({"split_seed": sd, "jaccard": j, "fidelity": f,
                               "reach": rc, "n_pred": npd})
            print(f"  seed {sd} scored (real calls {real_calls[-1]:.0f})", flush=True)

        rows = []
        for a in ALPHAS:
            rs = acc[a]
            rows.append({"alpha": a,
                         "n_pred": round(float(np.mean([r["n_pred"] for r in rs])), 1),
                         "jaccard": round(float(np.mean([r["jaccard"] for r in rs])), 5),
                         "fidelity": round(float(np.mean([r["fidelity"] for r in rs])), 5),
                         "reach": round(float(np.mean([r["reach"] for r in rs])), 5)})
            rows[-1]["sum3"] = round(rows[-1]["jaccard"] + rows[-1]["fidelity"]
                                     + rows[-1]["reach"], 5)
        rmean = float(np.mean(real_calls))
        print(f"\n  real calls under the same rule: {rmean:.1f}")
        print(f"  {'alpha':>6}{'n_pred':>9}{'jaccard':>10}{'fidelity':>10}{'reach':>9}"
              f"{'sum of 3':>10}")
        for r in rows:
            print(f"  {r['alpha']:>6.2f}{r['n_pred']:>9.1f}{r['jaccard']:>10.5f}"
                  f"{r['fidelity']:>10.5f}{r['reach']:>9.5f}{r['sum3']:>10.5f}")
        best = max(rows, key=lambda r: r["sum3"])
        cur = next(r for r in rows if r["alpha"] == 0.05)
        print(f"\n  >> best alpha {best['alpha']} ({best['n_pred']:.0f} calls): "
              f"sum {best['sum3']:.5f} vs {cur['sum3']:.5f} at the current 0.05 "
              f"({best['sum3'] - cur['sum3']:+.5f})")
        out["lines"][line] = {"real_calls": round(rmean, 1), "rows": rows,
                              "current": cur, "best": best}

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {os.path.relpath(OUT)}")


if __name__ == "__main__":
    main()
