"""Make the deviation gain depend on the TARGET, not just the line.

Why this and not more of the same. Both shipped knobs -- the global deviation gain and the
per-gene dispersion reallocation -- raise PDS monotonically until a *mandatory baseline
gate* stops them, and the replication tables show the gate binding long before the objective
turns over:

    K562  gene_var  lam=10  5/5  +0.00662 PDS-L1  +27.6 calls   <- shipped candidate
          gene_var  lam=5   4/5  +0.01177         +53.7
          gene_var  lam=3   2/5  +0.01712         +85.2
    RPE1  gene_var  lam=30  5/5  +0.00230         +16.1         <- shipped candidate
          gene_var  lam=10  3/5  +0.00619         +48.1
          gene_var  lam=3   0/5  +0.01644        +145.2

and the binding gate differs by line: K562 runs out of MAE (margin 0.00064 at the winner),
RPE1 runs out of DE-direction (margin 0.00109). So the way to buy more PDS is not a bigger
gain, it is to stop spending the gate budget where amplification buys nothing.

It buys nothing on UNMEASURABLE targets. 53.5% of K562 knockdowns and 34.4% of RPE1's move
the transcriptome less than the non-targeting control floor (`outputs/measurability_prior
.json`). For those rows the truth is noise: amplifying the prediction cannot improve
discrimination -- there is nothing to discriminate -- but it does inflate |pred - truth|,
and that is precisely the MAE that gates K562. Meanwhile the same global gain under-serves
the strong responders, which are the rows PDS and the DEG call count actually come from.

We can tell the two apart BEFORE querying. Donor strength predicts recipient measurability
with AUC 0.826 (K562) / 0.802 (RPE1); it is a measurement from the other screen and uses no
recipient label for the row being scored. The model's own predicted magnitude is a second
such signal.

So: a per-row gain, monotone in a pre-query measurability signal, with the same mean as the
shipped constant.

    r_i = F(signal_i)           empirical CDF, fitted on TRAIN rows only
    g_i = g0 + s * (2 r_i - 1)  clipped below at G_FLOOR

`s = 0` is exactly the shipped model, so the degenerate row must reproduce the shipped
numbers digit for digit -- that check is asserted, not assumed. The CDF is fitted on train
and frozen, so a row's gain never depends on which other rows are in the query batch.

Arms: `donor` (donor strength), `predmag` (the model's own predicted magnitude) and `both`
(mean of the two ranks). Same eligibility rule as scripts 20/21: clear all three mandatory
gates on 5/5 dev panels AND beat the shipped gain on BOTH PDS variants on 5/5.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vcnext import compat                                      # noqa: E402,F401
from vcnext.serve import build_vcnext_model, GAIN, WEIGHTS     # noqa: E402

SEEDS = (20261218, 9137, 777, 31337, 101)
ARMS = ("donor", "predmag", "both")
SPREADS = (0.0, 0.2, 0.4, 0.6, 0.8)
G_FLOOR = 0.5
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs",
                   "target_conditional_gain.json")


class TargetGain:
    """Per-row gain, monotone in a pre-query measurability signal, mean-preserving."""

    def __init__(self, geo, data, prior, g0, train_idx):
        self.geo, self.data, self.g0 = geo, data, float(g0)
        self.strength = np.asarray(prior.strength, dtype=np.float64)
        # Reference distributions come from TRAIN rows only and are then frozen, so a row's
        # gain is a property of that row and not of the batch it is scored in.
        self.ref_strength = np.sort(self.strength[train_idx])
        self.ref_mag = None

    def set_magnitude_reference(self, train_idx):
        p = self.geo.predict(np.asarray(train_idx, dtype=np.int64), WEIGHTS)
        self.ref_mag = np.sort(np.abs(p - self.geo.mean).mean(1).astype(np.float64))

    @staticmethod
    def _rank(values, reference):
        """Empirical CDF of `values` under `reference`, in [0, 1]."""
        return np.searchsorted(reference, values, side="right") / max(len(reference), 1)

    def ranks(self, q, pred, arm):
        rs = self._rank(self.strength[q], self.ref_strength)
        if arm == "donor":
            return rs
        rm = self._rank(np.abs(pred - self.geo.mean).mean(1).astype(np.float64),
                        self.ref_mag)
        return rm if arm == "predmag" else 0.5 * (rs + rm)

    def apply(self, pred, q, arm, spread):
        """`pred` is the RAW (gain 1.0) prediction for rows `q`."""
        if spread == 0.0:
            g = np.full(len(q), self.g0)
        else:
            g = self.g0 + spread * (2.0 * self.ranks(q, pred, arm) - 1.0)
            g = np.maximum(g, G_FLOOR)
        x = self.geo.mean + (pred - self.geo.mean) * g[:, None]
        ok = self.data.target_col[q] >= 0
        x[np.flatnonzero(ok), self.data.target_col[q][ok]] = self.geo.dip
        return x.astype(np.float32), g


def main():
    out = {"seeds": list(SEEDS), "arms": list(ARMS), "spreads": list(SPREADS),
           "gain_floor": G_FLOOR,
           "signal": "empirical CDF of a pre-query measurability signal, fitted on train",
           "rule": "largest spread clearing PDS-L1, MAE and DE-direction vs "
                   "Perturbation-Mean on 5/5 dev panels, AND beating the shipped global "
                   "gain on both PDS variants on 5/5",
           "lines": {}}

    for line in ("K562", "RPE1"):
        g0 = GAIN[line]
        print(f"\n{'#'*78}\n### {line}  (spread 0 = shipped global gain {g0})\n{'#'*78}",
              flush=True)
        acc = {(a, s): [] for a in ARMS for s in SPREADS}

        for sd in SEEDS:
            _, ctx = build_vcnext_model(line, split_seed=sd, fit_uncertainty=False,
                                        gain=1.0)
            d, sp, geo, prior = ctx["data"], ctx["splits"], ctx["geometry"], ctx["prior"]
            from virtualcell.phase27.evaluator import ControlNull, Evaluator
            dev = np.asarray(sp["dev_idx"], dtype=np.int64)
            tr = np.asarray(sp["train_idx"], dtype=np.int64)
            ev = Evaluator(d.target_key[dev], d.gene_ensg, d.target_col[dev],
                           d.delta[dev], ControlNull(d.control_delta))
            nG = len(d.gene_ensg)
            base, _ = ev.score(np.broadcast_to(geo.mean, (len(dev), nG)).copy())
            gates = {"pds_l1": float(base["pds_l1"]), "mae": float(base["mae"]),
                     "dir": float(base["direction_at_de_proxy"])}

            T = TargetGain(geo, d, prior, g0, tr)
            T.set_magnitude_reference(tr)
            praw = geo.predict(dev, WEIGHTS)
            deg, _ = ev.score(T.apply(praw, dev, ARMS[0], 0.0)[0])

            for arm in ARMS:
                for spread in SPREADS:
                    x, g = T.apply(praw, dev, arm, spread)
                    s, _ = ev.score(x)
                    acc[(arm, spread)].append({
                        "split_seed": sd,
                        "pds_l1": float(s["pds_l1"]),
                        "pds_cosine": float(s["pds_cosine"]),
                        "calls": float(s["mean_pred_calls"]),
                        "overlap": float(s["des_overlap_proxy"]),
                        "gain_mean": float(g.mean()), "gain_min": float(g.min()),
                        "gain_max": float(g.max()),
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
            print(f"  seed {sd} scored  (degenerate pds_l1 {deg['pds_l1']:.5f} "
                  f"calls {deg['mean_pred_calls']:.1f})", flush=True)

        rows = []
        for (arm, spread), rs in acc.items():
            n = len(rs)
            r = {"arm": arm, "spread": spread, "is_degenerate": spread == 0.0,
                 "seeds_all_three": int(sum(x["all_three"] for x in rs)),
                 "seeds_beat_l1": int(sum(x["d_pds_l1"] > 0 for x in rs)),
                 "seeds_beat_cos": int(sum(x["d_pds_cos"] > 0 for x in rs)),
                 "d_pds_l1_mean": round(float(np.mean([x["d_pds_l1"] for x in rs])), 5),
                 "d_pds_cos_mean": round(float(np.mean([x["d_pds_cos"] for x in rs])), 5),
                 "d_calls_mean": round(float(np.mean([x["d_calls"] for x in rs])), 1),
                 "d_overlap_mean": round(float(np.mean([x["d_overlap"] for x in rs])), 5),
                 "dir_margin_min": round(float(min(x["dir_margin"] for x in rs)), 5),
                 "mae_margin_min": round(float(min(x["mae_margin"] for x in rs)), 5),
                 "gain_range": [round(float(np.mean([x["gain_min"] for x in rs])), 3),
                                round(float(np.mean([x["gain_max"] for x in rs])), 3)],
                 "n_seeds": n}
            r["eligible"] = bool(r["seeds_all_three"] == n and r["seeds_beat_l1"] == n
                                 and r["seeds_beat_cos"] == n and not r["is_degenerate"])
            rows.append(r)

        # The spread-0 rows must be the shipped model exactly, on every arm.
        for r in rows:
            if r["is_degenerate"]:
                assert (r["d_pds_l1_mean"], r["d_pds_cos_mean"], r["d_calls_mean"]) == \
                    (0.0, 0.0, 0.0), "spread 0 must reproduce the shipped gain exactly"

        rows.sort(key=lambda r: (r["arm"], r["spread"]))
        print(f"\n  {'arm':<10}{'spread':>7}{'all3':>7}{'L1':>5}{'cos':>5}"
              f"{'dPDS-L1':>10}{'dPDS-cos':>10}{'dcalls':>9}{'dovlp':>9}"
              f"{'dirmin':>9}{'maemin':>9}{'gain range':>16}  elig")
        for r in rows:
            print(f"  {r['arm']:<10}{r['spread']:>7.1f}{r['seeds_all_three']:>5}/5"
                  f"{r['seeds_beat_l1']:>4}{r['seeds_beat_cos']:>5}"
                  f"{r['d_pds_l1_mean']:>+10.5f}{r['d_pds_cos_mean']:>+10.5f}"
                  f"{r['d_calls_mean']:>+9.1f}{r['d_overlap_mean']:>+9.5f}"
                  f"{r['dir_margin_min']:>+9.5f}{r['mae_margin_min']:>+9.5f}"
                  f"{str(r['gain_range']):>16}  {'YES' if r['eligible'] else '-'}")

        elig = [r for r in rows if r["eligible"]]
        pick = max(elig, key=lambda r: r["d_pds_l1_mean"]) if elig else None
        print(f"\n  WINNER: {pick['arm']} spread {pick['spread']} "
              f"(+{pick['d_pds_l1_mean']:.5f} PDS-L1, {pick['d_calls_mean']:+.1f} calls)"
              if pick else "\n  WINNER: none -- no arm clears the rule; keep the constant gain")
        out["lines"][line] = {"g0": g0, "rows": rows, "winner": pick}

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {os.path.relpath(OUT)}")


if __name__ == "__main__":
    main()
