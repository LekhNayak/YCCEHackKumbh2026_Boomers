"""A magnitude head: per-gene and per-target deviation calibration, nested on the global gain.

WHY. Three of the six scored `vcc2026` members in `cell_eval2` 0.22.0 are bounded above by
how many genes the prediction CALLS relative to the reference's budget:

    de_sig_jaccard                      = |R n P| / |R u P|
    de_direction_fidelity_yield_raw     = k / max(n_pred, n_conf)
    de_direction_reach_raw              = k* / N_conf

MED-01 scores pseudobulk PROXIES of these, not the Wilcoxon originals (we have no cell-level
counts, so no p-values), so the exact numbers do not transfer -- but the structure does, and
the proxy shows it: `des_overlap_proxy` is 0.203 against a truth ceiling of 0.948. At the
shipped gains we call 217 (K562) and 488 (RPE1) genes where the real medians are 991 and
2130. The field's documented failure is OVER-calling by 3-100x; ours is the mirror image.

The global deviation gain is the only lever on call count we currently have, and it is
pinned by the MAE and DE-direction gates (gain 1.7 fails on both lines). It is also blunt:
it multiplies every gene by the same number, including the genes that should be zero, which
is precisely why MAE degrades as it rises.

The call mask is a per-row Benjamini-Hochberg test at 5% on ``z = |delta| / sd_control``,
with ``sd_control`` a PER-GENE quantity. So a gene's chance of being called depends on its
own control sd, and a systematic per-gene under-prediction is invisible to a global scale.
That is what this head corrects.

THE MODEL. With v = pred - mean the predicted deviation:

    x = mean + (a_gene * v) * b_target       then    x[i, target_col[i]] = dip

  a_gene  per-gene least-squares rescale, SHRUNK toward the shipped global gain g0:

              a_j = (S_vy[j] + lam * g0 * S_vv[j]) / ((1 + lam) * S_vv[j])

          at lam -> inf this is exactly a_j = g0 for every gene, i.e. the shipped model.
          The family is NESTED on the current operating point, so the head can only be
          adopted if it beats its own degenerate case.

  b_target  a per-target amplitude multiplier regressed on the model's existing signals
          (donor strength, kernel distance, shared fraction, predicted magnitude), fitting
          the true ratio r = <v, y> / <v, v>.

WHERE EACH PIECE IS FIT. Both on `calib` (206 rows), the partition reserved for exactly this
kind of post-hoc calibration and nothing else -- the same partition the uncertainty head
uses. Fitting on `train` is not an option: the kernel ridge interpolates its own training
rows, so a_j fitted there would be fitted on in-sample predictions and would learn a scale
of roughly 1 regardless of the truth.

SELECTION. lam and the arm are chosen on `val` under the SAME mandatory-baseline gate the
gain used -- val MAE <= Perturbation-Mean and val DE-direction >= Perturbation-Mean -- and
the winner is then required to clear all three gates on the `dev` panel of five split seeds
before it may ship (`scripts/16_gain_replication.py` sets that precedent, and gain 1.55 is
the reason it exists).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vcnext import compat                                     # noqa: E402
from vcnext.serve import build_vcnext_model, GAIN, WEIGHTS    # noqa: E402

LAMBDAS = (np.inf, 100.0, 30.0, 10.0, 3.0, 1.0, 0.3)
ARMS = ("gene", "gene_target", "target")
CLIP = (0.25, 4.0)
SEEDS = [20261218, 9137, 777, 31337, 101]
KEYS = ("pds_l1", "pds_cosine", "mae", "direction_at_de_proxy", "des_overlap_proxy",
        "des_offtarget_proxy", "delta_pearson_degs_proxy", "dispersion_ratio",
        "mean_pred_calls")


def target_features(geo, prior, q, v):
    """Per-target signals, all available at serve time for an unseen target."""
    q = np.asarray(q, dtype=np.int64)
    dist = 1.0 - (geo.response_profile[q] @ geo.response_profile[geo.obs].T).max(1)
    comp = geo.components(q, WEIGHTS)
    tot = comp["shared_norm"] + comp["specific_norm"]
    shared = comp["shared_norm"] / np.maximum(tot, 1e-9)
    return np.column_stack([
        dist, prior.strength[q], prior.have[q].astype(np.float64), shared,
        np.abs(v).mean(1), np.linalg.norm(v, axis=1),
    ]).astype(np.float64)


class Head:
    """Per-gene and per-target deviation calibration, fitted on `calib` only."""

    def __init__(self, geo, rec, prior, cal, g0):
        self.geo, self.rec, self.prior, self.g0 = geo, rec, prior, float(g0)
        v = (geo.predict(cal, WEIGHTS) - geo.mean).astype(np.float64)
        y = (rec.delta[cal] - geo.mean).astype(np.float64)
        # Drop each row's own on-target column: predict() overwrites it with the median dip
        # afterwards, so letting it drive the fit would calibrate to a discarded constant.
        w = np.ones_like(v)
        g = rec.target_col[cal] >= 0
        w[np.flatnonzero(g), rec.target_col[cal][g]] = 0.0
        self.S_vv = (w * v * v).sum(0)
        self.S_vy = (w * v * y).sum(0)
        self.ok = self.S_vv > 1e-12
        num, den = (w * v * y).sum(1), (w * v * v).sum(1)
        self.r_cal = np.clip(np.where(den > 1e-12, num / np.maximum(den, 1e-12), self.g0),
                             *CLIP)
        self.X_cal = target_features(geo, prior, cal, v)
        self._tgt = None

    def a_gene(self, lam):
        """Per-gene scale, shrunk toward the global gain. lam=inf returns g0 exactly."""
        a = np.full(len(self.S_vv), self.g0)
        if np.isfinite(lam):
            o = self.ok
            a[o] = (self.S_vy[o] + lam * self.g0 * self.S_vv[o]) / \
                   ((1.0 + lam) * self.S_vv[o])
        return np.clip(a, *CLIP)

    def target_model(self):
        if self._tgt is None:
            from sklearn.ensemble import GradientBoostingRegressor
            self._tgt = GradientBoostingRegressor(
                n_estimators=200, max_depth=2, learning_rate=0.05,
                random_state=0).fit(self.X_cal, self.r_cal)
        return self._tgt

    def apply(self, pred, q, *, lam, arm):
        q = np.asarray(q, dtype=np.int64)
        v = (pred - self.geo.mean).astype(np.float64)
        # `a_gene` carries g0 inside it; the per-target `b` estimates the FULL ratio. Only
        # one of the two may supply the global scale or it is applied twice, so the
        # target-only arm starts from 1.0 and the combined arm takes b relative to g0.
        a = (self.a_gene(lam) if arm in ("gene", "gene_target")
             else np.ones(v.shape[1]))
        x = v * a
        if arm in ("gene_target", "target"):
            b = np.clip(self.target_model().predict(target_features(
                self.geo, self.prior, q, v)), *CLIP)
            x = x * ((b / self.g0) if arm == "gene_target" else b)[:, None]
        out = self.geo.mean + x
        g = self.rec.target_col[q] >= 0
        out[np.flatnonzero(g), self.rec.target_col[q][g]] = self.geo.dip
        return out.astype(np.float32)


def run_line(line, split_seed, *, verbose=True):
    g0 = GAIN[line]
    model, ctx = build_vcnext_model(line, split_seed=split_seed, fit_uncertainty=False,
                                     gain=1.0)                 # RAW; the head adds scale
    d, sp, geo, prior = ctx["data"], ctx["splits"], ctx["geometry"], ctx["prior"]
    from virtualcell.phase27.evaluator import ControlNull, Evaluator

    def panel(idx):
        return Evaluator(d.target_key[idx], d.gene_ensg, d.target_col[idx],
                         d.delta[idx], ControlNull(d.control_delta))

    val = np.asarray(sp["val_idx"], dtype=np.int64)
    dev = np.asarray(sp["dev_idx"], dtype=np.int64)
    ev_val, ev_dev = panel(val), panel(dev)
    pv, pd_ = geo.predict(val, WEIGHTS), geo.predict(dev, WEIGHTS)
    nG = len(d.gene_ensg)

    bv, _ = ev_val.score(np.broadcast_to(geo.mean, (len(val), nG)).copy())
    bd, _ = ev_dev.score(np.broadcast_to(geo.mean, (len(dev), nG)).copy())
    gates = {"val_mae": float(bv["mae"]), "val_dir": float(bv["direction_at_de_proxy"]),
             "dev_pds": float(bd["pds_l1"]), "dev_mae": float(bd["mae"]),
             "dev_dir": float(bd["direction_at_de_proxy"])}
    head = Head(geo, d, prior, np.asarray(sp["calib_idx"], dtype=np.int64), g0)

    rows = []
    for arm in ARMS:
        lams = (np.inf,) if arm == "target" else LAMBDAS
        for lam in lams:
            sv, _ = ev_val.score(head.apply(pv, val, lam=lam, arm=arm))
            sd, _ = ev_dev.score(head.apply(pd_, dev, lam=lam, arm=arm))
            ok_m = sv["mae"] <= gates["val_mae"]
            ok_d = sv["direction_at_de_proxy"] >= gates["val_dir"]
            rows.append({
                "arm": arm, "lam": (None if not np.isfinite(lam) else float(lam)),
                "is_shipped_degenerate": bool(arm == "gene" and not np.isfinite(lam)),
                "val_pds_l1": float(sv["pds_l1"]), "val_mae": float(sv["mae"]),
                "val_direction": float(sv["direction_at_de_proxy"]),
                "val_passes": bool(ok_m and ok_d),
                "dev": {k: float(sd[k]) for k in KEYS},
                "dev_all_three": bool(sd["pds_l1"] > gates["dev_pds"]
                                      and sd["mae"] < gates["dev_mae"]
                                      and sd["direction_at_de_proxy"] > gates["dev_dir"]),
            })
            if verbose:
                r = rows[-1]
                tag = "  <- shipped" if r["is_shipped_degenerate"] else ""
                print(f"  {arm:<12} lam {str(r['lam']):<6} val pds {sv['pds_l1']:.5f} "
                      f"mae {sv['mae']:.5f} dir {sv['direction_at_de_proxy']:.5f} "
                      f"[{'pass' if r['val_passes'] else 'FAIL'}] | dev pds "
                      f"{sd['pds_l1']:.5f} calls {sd['mean_pred_calls']:.0f} "
                      f"overlap {sd['des_overlap_proxy']:.5f}{tag}", flush=True)
    return rows, gates, head


def main():
    out = {"gain_baseline": GAIN, "lambdas": [None if not np.isfinite(l) else l
                                              for l in LAMBDAS],
           "clip": list(CLIP), "arms": list(ARMS), "selection_seed": SEEDS[0], "lines": {}}
    for line in ("K562", "RPE1"):
        print(f"\n{'#'*72}\n### {line}  (global gain baseline g0 = {GAIN[line]})\n{'#'*72}",
              flush=True)
        rows, gates, _ = run_line(line, SEEDS[0])
        base = next(r for r in rows if r["is_shipped_degenerate"])
        passing = [r for r in rows if r["val_passes"]]
        pick = max(passing or rows, key=lambda r: r["val_pds_l1"])
        print(f"  shipped degenerate: val pds {base['val_pds_l1']:.5f}  "
              f"dev pds {base['dev']['pds_l1']:.5f}  calls {base['dev']['mean_pred_calls']:.0f}")
        print(f"  >> BEST GATED: arm {pick['arm']} lam {pick['lam']}  "
              f"val pds {pick['val_pds_l1']:.5f}  dev pds {pick['dev']['pds_l1']:.5f}  "
              f"calls {pick['dev']['mean_pred_calls']:.0f}  "
              f"overlap {pick['dev']['des_overlap_proxy']:.5f}")
        beats = pick["val_pds_l1"] > base["val_pds_l1"] and not pick["is_shipped_degenerate"]
        print(f"  >> head beats its own degenerate case on val PDS: {beats}")
        out["lines"][line] = {"gates": gates, "rows": rows,
                              "shipped_degenerate": base, "best_gated": pick,
                              "head_beats_degenerate_on_val": bool(beats)}
    os.makedirs("outputs", exist_ok=True)
    json.dump(out, open("outputs/magnitude_head.json", "w"), indent=2, default=float)
    print("\nwrote outputs/magnitude_head.json")


if __name__ == "__main__":
    main()
