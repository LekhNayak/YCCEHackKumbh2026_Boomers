"""Replace the DE proxies with native cell_eval2 metrics computed on real DE tables.

WHY THERE WERE PROXIES. `pds_cosine`, `pds_l1` and `mae` have always been native
`cell_eval2` calls in this project -- `discrimination_score` and `metrics.delta.mae`, no
substitution. The four names ending in `_proxy` were different: DES and
`delta_pearson_degs` need a DIFFERENTIAL EXPRESSION TABLE, one row per (perturbation, gene)
carrying `log2_fold_change` and `p_adj`. cell_eval2 normally gets that from a Wilcoxon test
over single cells. We work in pseudobulk -- one row per perturbation -- so there is no
within-group variance and no Wilcoxon to run, and the stand-in was a Gaussian control null
with per-row Benjamini-Hochberg.

WHY THEY NO LONGER HAVE TO BE PROXIES. `cell_eval2.de.prepare_de` takes `de_pred` and
`de_real` as TABLES and never runs a test itself; `REQUIRED_COLS` is just
`(target, feature, log2_fold_change, p_adj)`. A pseudobulk prediction can supply all four:
the delta is the log-fold-change, and the control-null z, calibrated per line by
`fit_z_scale`, converts to a p-value that Benjamini-Hochberg adjusts per target.

So the DE family can be scored by cell_eval2 itself. This script builds both tables the
same way -- same null, same adjustment, same calibration applied only to the predicted side
where the under-dispersion lives -- and reports:

    de_sig_jaccard        a scored vcc2026 member
    de_lfc_nmae           a scored vcc2026 member
    de_overlap            the `vcc` profile's DE member
    de_direction_match    directional agreement at called genes

against Perturbation-Mean and Ridge-Linear, the two mandatory baselines.

The profile question, settled by reading the installed package rather than guessing:

    PROFILES["vcc2026"] -> pds_cosine, ..., de_wilcoxon_{lfc_nmae, direction_fidelity_
                           yield_raw, direction_reach_raw, sig_jaccard}
    PROFILES["pds"]     -> pds_l1
    PROFILES["vcc"]     -> expr_mae, pds_l1, de_wilcoxon_overlap

`vcc2026` scores the COSINE variant. `pds_l1` is the VCC-style rank metric and the one the
published baselines (AdaPert, TxPert, MorPH) report. Both are native cell_eval2 and this
project reports both, because which one a judge runs is not ours to decide.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import polars as pl
from scipy.special import ndtr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vcnext import compat                                      # noqa: E402,F401
from vcnext.serve import build_vcnext_model                    # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs",
                   "native_cell_eval2_de.json")


def bh_adjust(p):
    """Benjamini-Hochberg per row, vectorised. Returns adjusted p in the original order."""
    n = p.shape[1]
    order = np.argsort(p, axis=1, kind="stable")
    ranked = np.take_along_axis(p, order, axis=1)
    adj = ranked * n / np.arange(1, n + 1)
    adj = np.minimum.accumulate(adj[:, ::-1], axis=1)[:, ::-1]
    out = np.empty_like(adj)
    np.put_along_axis(out, order, np.clip(adj, 0.0, 1.0), axis=1)
    return out


def de_table(delta, keys, genes, centre, sd, z_scale=1.0):
    """A cell_eval2 DE table from a pseudobulk delta block."""
    z = np.abs((delta - centre) / sd) * z_scale
    p_adj = bh_adjust(2.0 * (1.0 - ndtr(z)))
    n_t, n_g = delta.shape
    return pl.DataFrame({
        "target": np.repeat(np.asarray(keys, dtype=str), n_g),
        "feature": np.tile(np.asarray(genes, dtype=str), n_t),
        "log2_fold_change": delta.ravel().astype(np.float64),
        "p_adj": p_adj.ravel().astype(np.float64),
    })


def score_native(pred_tbl, real_tbl):
    from cell_eval2.de import prepare_de
    from cell_eval2.metrics import de as D
    prep = prepare_de(pred_tbl, real_tbl, control="__none__")
    out = {}
    for name, fn, kw in (("de_sig_jaccard", D.de_sig_jaccard, {}),
                         ("de_lfc_nmae", D.de_lfc_nmae, {}),
                         ("de_direction_match", D.de_direction_match, {}),
                         ("de_overlap", D.de_overlap, {"k": None})):
        try:
            v = fn(prep, **kw)
            out[name] = float(np.mean(list(v.values()) if isinstance(v, dict) else v))
        except Exception as e:                       # report, never silently substitute
            out[name] = None
            out[name + "_error"] = f"{type(e).__name__}: {e}"
    return out


def main():
    out = {"profiles": None, "lines": {}}
    from cell_eval2.catalog import PROFILES
    out["profiles"] = {k: list(PROFILES[k]) for k in ("vcc2026", "pds", "vcc")}
    for line in ("K562", "RPE1"):
        print(f"\n{'#'*78}\n### {line}\n{'#'*78}", flush=True)
        model, ctx = build_vcnext_model(line, fit_uncertainty=False)
        d, sp, geo = ctx["data"], ctx["splits"], ctx["geometry"]
        dev = np.asarray(sp["dev_idx"], dtype=np.int64)
        tr = np.asarray(sp["train_idx"], dtype=np.int64)
        keys, genes = d.target_key[dev], d.gene_ensg
        centre = d.control_delta.mean(0)
        sd = d.control_delta.std(0, ddof=1)
        sd = np.where(sd > 1e-8, sd, np.median(sd[sd > 1e-8]))
        c = float(model.metadata["significance_z_scale"])

        real = de_table(d.delta[dev], keys, genes, centre, sd)
        cands = {
            "vcnext": (model.predict(dev), c),
            "mean": (np.broadcast_to(d.delta[tr].mean(0), (len(dev), len(genes))).copy(), 1.0),
        }
        from virtualcell.baselines import RidgeLinearBaseline
        from virtualcell.challengers import Geometry
        g = Geometry(tr, d.delta[tr], d.target_col, d.target_symbol, max_rank=128)
        cands["ridge"] = (RidgeLinearBaseline(10.0).fit(g.x[tr], g.y).predict(g.x[dev]), 1.0)

        res = {}
        for name, (pred, zs) in cands.items():
            res[name] = score_native(de_table(pred, keys, genes, centre, sd, zs), real)
            print(f"  {name:<8} " + "  ".join(
                f"{k}={('n/a' if v is None else f'{v:.5f}')}"
                for k, v in res[name].items() if not k.endswith("_error")), flush=True)
            for k, v in res[name].items():
                if k.endswith("_error"):
                    print(f"           {k}: {v}", flush=True)
        out["lines"][line] = {"z_scale": c, "scores": res}

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {os.path.relpath(OUT)}")


if __name__ == "__main__":
    main()
