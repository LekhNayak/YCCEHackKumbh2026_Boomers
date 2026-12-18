"""Reallocate amplitude ACROSS genes at fixed total amplitude.

`scripts/17_magnitude_head.py` is a clean negative: every least-squares calibration, per-gene
or per-target, at every shrinkage, loses to the global gain it is nested on.  The direction of
the loss is systematic -- MAE and DE-direction improve while PDS, call count and DEG overlap
degrade -- and the reason is the estimator, not the idea.  `a = <v,y>/<v,v>` is the scale that
minimises SQUARED ERROR, and the MSE-optimal amplitude sits BELOW the shipped gain, which was
chosen to maximise PDS under a gate.  By Cauchy-Schwarz `<v,y>/<v,v> <= ||y||/||v||`, so a
regression fit can only ever shrink relative to a norm match.

Two consequences, and this script tests the second.

  1. MATCHING, NOT REGRESSING.  The estimator that targets dispersion is `a_j = sd(y_j) /
     sd(v_j)` -- make the predicted per-gene spread equal the true per-gene spread.  MMSE
     predictions are under-dispersed by construction, which is exactly what the dispersion
     ratio (1.65 vs 3.69 at gain 1.0) measures.

  2. REALLOCATION AT FIXED TOTAL AMPLITUDE.  A global norm match would ask for roughly 1/0.519
     = 1.93 on K562 (E3's predicted/true norm ratio), and the gain sweep already showed that
     anything at or above 1.7 fails the mandatory MAE gate.  So raising total amplitude is
     closed.  What is NOT closed is changing how the amplitude the gate already allows is
     DISTRIBUTED across genes.  The `*_fixed` arms rescale the per-gene vector so the total
     deviation energy over `calib` is identical to the shipped global gain's:

         c = g0 * ||v||_F / ||a (*) v||_F           a_fixed = c * a

     Total amplitude is unchanged by construction, so the MAE gate should be roughly
     preserved; what changes is that under-dispersed genes get more of it and over-dispersed
     genes less.  The call mask is a per-row BH test on `z = |delta| / sd_control` with a
     PER-GENE sd, so a reallocation toward genuinely variable genes is the aimed lever on
     call count -- which bounds three of `cell_eval2`'s six scored vcc2026 members.

Arms, all fitted on `calib` only and all nested on the shipped operating point at lam = inf:

    gene_var          a_j = sd(y_j)/sd(v_j), shrunk toward g0        (raises total amplitude)
    gene_var_fixed    the same, renormalised to the shipped total    (pure reallocation)
    gene_abs_fixed    mean|y_j| / mean|v_j|, renormalised            (robust variant)

Selection and replication follow the same rules as everywhere else in this project: gates on
`val` against Perturbation-Mean, and nothing ships without clearing all three on five split
seeds' dev panels.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vcnext import compat                                      # noqa: E402
from vcnext.serve import build_vcnext_model, GAIN, WEIGHTS     # noqa: E402

#: Shrinkage toward the shipped global gain. lam=inf IS the shipped model (a_j = g0 for
#: every gene); lam=0 is undamped per-gene matching. Same convention as script 17, so
#: "beats its own degenerate case" means the same thing in both.
LAMBDAS = (np.inf, 100.0, 30.0, 10.0, 3.0, 1.0, 0.3, 0.0)
ARMS = ("gene_var", "gene_var_fixed", "gene_abs_fixed")
CLIP = (0.1, 8.0)
SEEDS = [20261218, 9137, 777, 31337, 101]
KEYS = ("pds_l1", "pds_cosine", "mae", "direction_at_de_proxy", "des_overlap_proxy",
        "des_offtarget_proxy", "delta_pearson_degs_proxy", "dispersion_ratio",
        "mean_pred_calls")


class Reallocator:
    """Per-gene dispersion matching, optionally renormalised to a fixed total amplitude."""

    def __init__(self, geo, rec, cal, g0):
        self.geo, self.rec, self.g0 = geo, rec, float(g0)
        v = (geo.predict(cal, WEIGHTS) - geo.mean).astype(np.float64)
        y = (rec.delta[cal] - geo.mean).astype(np.float64)
        m = np.ones_like(v)
        g = rec.target_col[cal] >= 0
        m[np.flatnonzero(g), rec.target_col[cal][g]] = 0.0
        self.v, self.m = v, m
        n = np.maximum(m.sum(0), 1.0)
        # Column moments with the on-target cells masked out of both sides.
        vv = (m * v * v).sum(0) / n
        yy = (m * y * y).sum(0) / n
        va = (m * np.abs(v)).sum(0) / n
        ya = (m * np.abs(y)).sum(0) / n
        self.ok = vv > 1e-12
        self.ratio_var = np.where(self.ok, np.sqrt(yy / np.maximum(vv, 1e-12)), self.g0)
        self.ratio_abs = np.where(va > 1e-12, ya / np.maximum(va, 1e-12), self.g0)
        self.energy_ref = float(np.sqrt((m * (self.g0 * v) ** 2).sum()))

    def a_for(self, arm, lam):
        if not np.isfinite(lam):
            # The degenerate case: the shipped global gain, with no per-gene structure at
            # all. Returned before the `_fixed` renormalisation, which would be a no-op on a
            # constant vector anyway but must not be allowed to perturb the baseline.
            return np.full(self.v.shape[1], self.g0)
        base = self.ratio_abs if arm == "gene_abs_fixed" else self.ratio_var
        a = (np.clip(base, *CLIP) + lam * self.g0) / (1.0 + lam)
        a = np.clip(a, *CLIP)
        if arm.endswith("_fixed"):
            e = float(np.sqrt((self.m * (a * self.v) ** 2).sum()))
            if e > 1e-12:
                a = a * (self.energy_ref / e)      # identical total deviation energy
            a = np.clip(a, *CLIP)
        return a

    def apply(self, pred, q, *, arm, lam):
        q = np.asarray(q, dtype=np.int64)
        out = self.geo.mean + (pred - self.geo.mean).astype(np.float64) * self.a_for(arm, lam)
        g = self.rec.target_col[q] >= 0
        out[np.flatnonzero(g), self.rec.target_col[q][g]] = self.geo.dip
        return out.astype(np.float32)


def main():
    out = {"gain_baseline": GAIN, "arms": list(ARMS), "clip": list(CLIP),
           "lambdas": [None if not np.isfinite(l) else l for l in LAMBDAS],
           "selection_seed": SEEDS[0], "lines": {}}
    for line in ("K562", "RPE1"):
        g0 = GAIN[line]
        print(f"\n{'#'*76}\n### {line}  (shipped global gain g0 = {g0})\n{'#'*76}", flush=True)
        model, ctx = build_vcnext_model(line, split_seed=SEEDS[0], fit_uncertainty=False,
                                         gain=1.0)
        d, sp, geo = ctx["data"], ctx["splits"], ctx["geometry"]
        from virtualcell.phase27.evaluator import ControlNull, Evaluator

        def panel(idx):
            return Evaluator(d.target_key[idx], d.gene_ensg, d.target_col[idx],
                             d.delta[idx], ControlNull(d.control_delta))

        val = np.asarray(sp["val_idx"], dtype=np.int64)
        dev = np.asarray(sp["dev_idx"], dtype=np.int64)
        ev_val, ev_dev = panel(val), panel(dev)
        pv, pdv = geo.predict(val, WEIGHTS), geo.predict(dev, WEIGHTS)
        nG = len(d.gene_ensg)
        bv, _ = ev_val.score(np.broadcast_to(geo.mean, (len(val), nG)).copy())
        gate_mae = float(bv["mae"]); gate_dir = float(bv["direction_at_de_proxy"])
        print(f"  val gates: MAE <= {gate_mae:.5f}, DE-direction >= {gate_dir:.5f}")

        R = Reallocator(geo, d, np.asarray(sp["calib_idx"], dtype=np.int64), g0)
        print(f"  per-gene sd ratio  median {np.median(R.ratio_var):.3f}  "
              f"p10 {np.percentile(R.ratio_var,10):.3f}  "
              f"p90 {np.percentile(R.ratio_var,90):.3f}   (g0 = {g0})")

        rows = []
        for arm in ARMS:
            for lam in LAMBDAS:
                sv, _ = ev_val.score(R.apply(pv, val, arm=arm, lam=lam))
                sd_, _ = ev_dev.score(R.apply(pdv, dev, arm=arm, lam=lam))
                ok = (sv["mae"] <= gate_mae
                      and sv["direction_at_de_proxy"] >= gate_dir)
                rows.append({"arm": arm,
                             "lam": (None if not np.isfinite(lam) else float(lam)),
                             "is_shipped_degenerate": bool(not np.isfinite(lam)),
                             "val_pds_l1": float(sv["pds_l1"]),
                             "val_mae": float(sv["mae"]),
                             "val_direction": float(sv["direction_at_de_proxy"]),
                             "val_passes": bool(ok),
                             "dev": {k: float(sd_[k]) for k in KEYS}})
                r = rows[-1]
                print(f"  {arm:<16} lam {str(r['lam']):<5} val pds {sv['pds_l1']:.5f} "
                      f"mae {sv['mae']:.5f} dir {sv['direction_at_de_proxy']:.5f} "
                      f"[{'pass' if ok else 'FAIL'}] | dev pds {sd_['pds_l1']:.5f} "
                      f"calls {sd_['mean_pred_calls']:.0f} "
                      f"overlap {sd_['des_overlap_proxy']:.5f} "
                      f"disp {sd_['dispersion_ratio']:.3f}"
                      + ("   <- SHIPPED global gain"
                         if r["is_shipped_degenerate"] and arm == ARMS[0] else ""),
                      flush=True)

        base = next(r for r in rows if r["is_shipped_degenerate"] and r["arm"] == ARMS[0])
        passing = [r for r in rows if r["val_passes"]
                   and not r["is_shipped_degenerate"]]
        pick = max(passing or [base], key=lambda r: r["val_pds_l1"])
        beats = (not pick["is_shipped_degenerate"]) and pick["val_pds_l1"] > base["val_pds_l1"]
        print(f"  >> BEST GATED: {pick['arm']} lam {pick['lam']}  "
              f"val pds {pick['val_pds_l1']:.5f} vs shipped {base['val_pds_l1']:.5f}  "
              f"dev calls {pick['dev']['mean_pred_calls']:.0f} vs "
              f"{base['dev']['mean_pred_calls']:.0f}")
        print(f"  >> beats the shipped global gain on val PDS: {beats}")
        out["lines"][line] = {"gate_val_mae": gate_mae, "gate_val_direction": gate_dir,
                              "sd_ratio_median": float(np.median(R.ratio_var)),
                              "rows": rows, "shipped": base, "best_gated": pick,
                              "beats_shipped_on_val": bool(beats)}
    os.makedirs("outputs", exist_ok=True)
    json.dump(out, open("outputs/dispersion_reallocation.json", "w"), indent=2, default=float)
    print("\nwrote outputs/dispersion_reallocation.json")


if __name__ == "__main__":
    main()
