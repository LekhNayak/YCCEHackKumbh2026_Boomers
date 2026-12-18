"""Why a per-target gain wins PDS-L1 and loses PDS-cosine, and whether that is fixable.

Script 23 made the deviation gain depend on the target. On K562 the `donor` arm bought a
lot of what the metric pays for:

    spread 0.4   +0.01117 PDS-L1   +88.9 calls   +0.01368 DES overlap   MAE still clearing
    spread 0.8   +0.01993 PDS-L1  +187.0 calls   +0.02545 DES overlap

and lost PDS-COSINE on 5 seeds out of 5, by up to -0.081. Since `cell_eval2` scores
`pds_cosine` and not `pds_l1`, that kills it -- unless the loss is an artefact.

It should be. Cosine distance is invariant to the scale of the predicted vector: their own
docstring says "the amplitude of the spike is irrelevant -- cosine is ...". Multiplying row
i of the prediction by a constant cannot change `cos(pred_i, y_j)` for any j, so it cannot
change target i's rank among competitors, so `pds_cosine` should not move AT ALL.

It moves because we do not actually multiply the row by a constant. `apply_gain` scales the
deviation and then OVERWRITES the on-target cell with the unscaled dip:

    x = mean + (pred - mean) * g        then        x[i, target_col[i]] = dip

With one global `g` that distortion is the same for every row and mostly cancels in the
ranking. With a per-target `g_i` it is not: a row with a small gain keeps a full-size dip
beside shrunken everything-else, so its DIRECTION rotates toward the dip axis, and the
rotation differs row by row. `exclude_target_gene=True` then drops that column from the
DIAGONAL comparison but keeps it in most off-diagonal ones, so the self-distance is
unchanged while the competitor distances move -- precisely the asymmetry that destroys a
rank metric.

The fix is to treat the dip like every other gene, scaling it with the same factor:

    x[i, target_col[i]] = mean[col] + (dip - mean[col]) * g_i

Then row i is a pure rescale of the un-gained row and `pds_cosine` becomes EXACTLY
invariant to the per-target gain -- not improved, invariant, which is a provable property
and not a fitted one. If that holds, the PDS-L1, call-count and overlap gains above come
for free.

This script measures three arms on one panel per line, so the claim is checked and not
argued:

    fixed_dip     what we ship now: scale the deviation, write the unscaled dip
    scaled_dip    scale the deviation, scale the dip with it
    no_dip_write  scale everything, never rewrite the dip (control)

Reported against the constant-gain model on the same panel.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vcnext import compat                                      # noqa: E402,F401
from vcnext.serve import build_vcnext_model, GAIN, WEIGHTS     # noqa: E402

_m = __import__("importlib").import_module("23_target_conditional_gain")
TargetGain, SEEDS = _m.TargetGain, _m.SEEDS
SPREADS = (0.0, 0.2, 0.4, 0.6, 0.8)
DIPS = ("fixed_dip", "scaled_dip", "no_dip_write", "scale_full")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs",
                   "dip_scaling.json")


def apply(geo, data, pred, q, g, dip_mode):
    """`pred` is the raw (gain 1.0) prediction; `g` is one gain per row."""
    if dip_mode == "scale_full":
        # Scale the WHOLE row, mean included, instead of the deviation from it. This is the
        # only variant that is a genuine per-row rescale, so cosine distance to every
        # reference is mathematically unchanged and pds_cosine must be exactly invariant.
        # L1 and the DEG call count still move, because both read absolute magnitude.
        x = pred * np.asarray(g)[:, None]
        ok = data.target_col[q] >= 0
        rows, cols = np.flatnonzero(ok), data.target_col[q][ok]
        x[rows, cols] = geo.dip * np.asarray(g)[rows]
        return x.astype(np.float32)
    x = geo.mean + (pred - geo.mean) * np.asarray(g)[:, None]
    if dip_mode == "no_dip_write":
        return x.astype(np.float32)
    ok = data.target_col[q] >= 0
    rows, cols = np.flatnonzero(ok), data.target_col[q][ok]
    if dip_mode == "fixed_dip":
        x[rows, cols] = geo.dip
    else:                                     # scaled_dip: the dip is a gene like any other
        x[rows, cols] = geo.mean[cols] + (geo.dip - geo.mean[cols]) * np.asarray(g)[rows]
    return x.astype(np.float32)


def main():
    out = {"seed": SEEDS[0], "spreads": list(SPREADS), "dip_modes": list(DIPS),
           "arm": "donor", "lines": {}}
    for line in ("K562", "RPE1"):
        g0 = GAIN[line]
        print(f"\n{'#'*78}\n### {line}  (constant gain {g0})\n{'#'*78}", flush=True)
        _, ctx = build_vcnext_model(line, split_seed=SEEDS[0], fit_uncertainty=False,
                                    gain=1.0)
        d, sp, geo, prior = ctx["data"], ctx["splits"], ctx["geometry"], ctx["prior"]
        from virtualcell.phase27.evaluator import ControlNull, Evaluator
        dev = np.asarray(sp["dev_idx"], dtype=np.int64)
        tr = np.asarray(sp["train_idx"], dtype=np.int64)
        ev = Evaluator(d.target_key[dev], d.gene_ensg, d.target_col[dev], d.delta[dev],
                       ControlNull(d.control_delta))
        base, _ = ev.score(np.broadcast_to(geo.mean, (len(dev), len(d.gene_ensg))).copy())
        gates = {"mae": float(base["mae"]), "dir": float(base["direction_at_de_proxy"]),
                 "pds_l1": float(base["pds_l1"])}
        T = TargetGain(geo, d, prior, g0, tr)
        T.set_magnitude_reference(tr)
        praw = geo.predict(dev, WEIGHTS)
        ranks = T.ranks(dev, praw, "donor")

        rows = []
        ref = {}
        for dip in DIPS:
            for spread in SPREADS:
                g = (np.full(len(dev), g0) if spread == 0.0
                     else np.maximum(g0 + spread * (2.0 * ranks - 1.0), _m.G_FLOOR))
                s, _ = ev.score(apply(geo, d, praw, dev, g, dip))
                if spread == 0.0:
                    ref[dip] = s
                r = {"dip_mode": dip, "spread": spread,
                     "pds_l1": round(float(s["pds_l1"]), 5),
                     "pds_cosine": round(float(s["pds_cosine"]), 5),
                     "mae": round(float(s["mae"]), 5),
                     "calls": round(float(s["mean_pred_calls"]), 1),
                     "overlap": round(float(s["des_overlap_proxy"]), 5),
                     "d_pds_l1": round(float(s["pds_l1"] - ref[dip]["pds_l1"]), 5),
                     "d_pds_cos": round(float(s["pds_cosine"] - ref[dip]["pds_cosine"]), 5),
                     "d_calls": round(float(s["mean_pred_calls"]
                                            - ref[dip]["mean_pred_calls"]), 1),
                     "gates_ok": bool(s["mae"] < gates["mae"]
                                      and s["direction_at_de_proxy"] > gates["dir"]
                                      and s["pds_l1"] > gates["pds_l1"])}
                rows.append(r)
        print(f"  {'dip mode':<14}{'spread':>7}{'pds_l1':>10}{'pds_cos':>10}{'dPDS-L1':>10}"
              f"{'dPDS-cos':>10}{'calls':>8}{'dcalls':>8}{'mae':>9}{'ovlp':>9}  gates")
        for r in rows:
            print(f"  {r['dip_mode']:<14}{r['spread']:>7.1f}{r['pds_l1']:>10.5f}"
                  f"{r['pds_cosine']:>10.5f}{r['d_pds_l1']:>+10.5f}{r['d_pds_cos']:>+10.5f}"
                  f"{r['calls']:>8.1f}{r['d_calls']:>+8.1f}{r['mae']:>9.5f}"
                  f"{r['overlap']:>9.5f}  {'ok' if r['gates_ok'] else 'FAIL'}")
        drift = {m: max(abs(r["d_pds_cos"]) for r in rows if r["dip_mode"] == m)
                 for m in DIPS}
        for m in DIPS:
            print(f"  >> {m:<13} max |d pds_cosine| over all spreads: {drift[m]:.6f} "
                  f"{'(INVARIANT)' if drift[m] < 1e-4 else ''}")
        out["lines"][line] = {"g0": g0, "gates": gates, "rows": rows,
                              "max_abs_cosine_drift": drift}

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {os.path.relpath(OUT)}")


if __name__ == "__main__":
    main()
