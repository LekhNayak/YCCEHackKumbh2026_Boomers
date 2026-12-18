"""Consolidate every run's metrics.json into one table.

    python scripts/summarize_results.py
"""

from __future__ import annotations

import glob
import json
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
KEYS = ("pds_cosine", "mae", "mse", "des_surrogate", "delta_pearson_degs", "dispersion_ratio")


def row(name, r):
    return (f"{name:34s} " + " ".join(f"{r.get(k, float('nan')):>9.4f}" for k in KEYS))


def header():
    h = f"{'predictor':34s} " + " ".join(f"{k[:9]:>9s}" for k in KEYS)
    return h + "\n" + "-" * len(h)


def main():
    for mp in sorted(glob.glob(os.path.join(ROOT, "outputs", "*", "model_v1", "metrics.json"))):
        tag = os.path.basename(os.path.dirname(os.path.dirname(mp)))
        with open(mp) as fh:
            m = json.load(fh)
        res, meta = m["results"], m.get("meta", {})
        print(f"\n{'='*96}\n{tag}   "
              f"(select_on={meta.get('select_on','?')}, best_epoch={meta.get('best_epoch','?')}, "
              f"{meta.get('train_seconds','?')}s, {meta.get('n_parameters',0):,} params)")
        for part in ("val", "test"):
            keys = [k for k in res if k.endswith(":" + part)]
            if not keys:
                continue
            print(f"\n  --- {part.upper()} ---")
            print("  " + header().replace("\n", "\n  "))
            order = ["control_zero", "perturbation_mean", "mean_plus_self_knockdown",
                     "ridge_linear", "gpc_rlr_v1"]
            for n in order:
                k = f"{n}:{part}"
                if k in res:
                    print("  " + row(n, res[k]))

        v, t = res.get("gpc_rlr_v1:val", {}), res.get("gpc_rlr_v1:test", {})
        pm, rl = res.get("perturbation_mean:test", {}), res.get("ridge_linear:test", {})
        if t and pm and rl:
            print(f"\n  TEST gates (clean -- selection used validation only):")
            print(f"    PDS beats Perturbation-Mean : "
                  f"{t['pds_cosine'] > pm['pds_cosine']}  "
                  f"({t['pds_cosine']:.4f} vs {pm['pds_cosine']:.4f})")
            print(f"    PDS beats Ridge-Linear      : "
                  f"{t['pds_cosine'] > rl['pds_cosine']}  "
                  f"({t['pds_cosine']:.4f} vs {rl['pds_cosine']:.4f})")
            print(f"    MAE beats Ridge-Linear      : "
                  f"{t['mae'] < rl['mae']}  ({t['mae']:.4f} vs {rl['mae']:.4f})")
            print(f"    val->test PDS drop          : "
                  f"{v.get('pds_cosine', 0) - t['pds_cosine']:+.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
