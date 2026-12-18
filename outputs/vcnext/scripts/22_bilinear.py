"""Evaluate the Ahlmann-Eltze bilinear predictor, and ask whether it is under-dispersed.

The question is NOT "does it beat the kernel model" -- this project's model already beats
Ridge-Linear by about 0.11 PDS-L1, and a published BASELINE is not expected to overturn that.
The question is whether it fails DIFFERENTLY. Specifically:

  1. DISPERSION. The kernel predictor is a smoother, so its output is a weighted average of
     training responses and is under-dispersed by construction (dispersion ratio 1.65 vs a
     truth of 3.69 at gain 1.0; per-gene sd ratio ~2.6). Post-hoc rescaling is gate-limited.
     A bilinear map carries no such guarantee. Does it reach a higher dispersion ratio and a
     higher CALL COUNT at an MAE that still clears Perturbation-Mean? Call count bounds three
     of cell_eval2's six scored vcc2026 members, so this is the live question.

  2. DECORRELATION. If the two predictors' per-target errors are weakly correlated, the
     bilinear model is a useful ensemble member even while losing outright. The per-target
     error correlation is reported for exactly that reason.

  3. THE PAIRED-SCREEN BASIS. Their best reported variant takes the embedding from the PCA of
     the OTHER Replogle dataset. `basis="donor"` reproduces that; `basis="both"` combines.
     This is a third distinct way to use a paired screen and it is theirs, not ours.

Everything is fitted on `train` only and scored with the comparison entry's own `Evaluator`
on `val` and `dev`, against the same mandatory baselines as every other claim here.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vcnext import compat                                      # noqa: E402
from vcnext.bilinear import fit_bilinear                       # noqa: E402
from vcnext.serve import build_vcnext_model, GAIN, WEIGHTS     # noqa: E402

RANKS = (16, 32, 64, 128)
BASES = ("own", "donor", "both")
KEYS = ("pds_l1", "pds_cosine", "mae", "direction_at_de_proxy", "des_overlap_proxy",
        "des_offtarget_proxy", "delta_pearson_degs_proxy", "dispersion_ratio",
        "mean_pred_calls")


def main():
    out = {"ranks": list(RANKS), "bases": list(BASES), "ridge": 0.1,
           "split_seed": 20261218, "lines": {}}
    for line in ("K562", "RPE1"):
        print(f"\n{'#'*80}\n### {line}\n{'#'*80}", flush=True)
        _, ctx = build_vcnext_model(line, split_seed=20261218, fit_uncertainty=False,
                                    gain=1.0)
        d, sp, geo, prior = ctx["data"], ctx["splits"], ctx["geometry"], ctx["prior"]
        from virtualcell.phase27.evaluator import ControlNull, Evaluator

        def panel(idx):
            return Evaluator(d.target_key[idx], d.gene_ensg, d.target_col[idx],
                             d.delta[idx], ControlNull(d.control_delta))

        tr = np.asarray(sp["train_idx"], dtype=np.int64)
        val = np.asarray(sp["val_idx"], dtype=np.int64)
        dev = np.asarray(sp["dev_idx"], dtype=np.int64)
        ev_val, ev_dev = panel(val), panel(dev)
        nG = len(d.gene_ensg)

        bmean, _ = ev_dev.score(np.broadcast_to(geo.mean, (len(dev), nG)).copy())
        gates = {"pds_l1": float(bmean["pds_l1"]), "mae": float(bmean["mae"]),
                 "dir": float(bmean["direction_at_de_proxy"])}
        truth, _ = ev_dev.score(d.delta[dev])
        print(f"  Perturbation-Mean dev: pds_l1 {gates['pds_l1']:.5f} "
              f"mae {gates['mae']:.5f} dir {gates['dir']:.5f}")
        print(f"  truth dispersion {truth['dispersion_ratio']:.3f}  "
              f"calls {truth['mean_pred_calls']:.0f}")

        # the shipped kernel model, at its frozen gain, for reference and for error corr
        kern_dev = (geo.mean + (geo.predict(dev, WEIGHTS) - geo.mean) * GAIN[line])
        kc = d.target_col[dev] >= 0
        kern_dev[np.flatnonzero(kc), d.target_col[dev][kc]] = geo.dip
        sk, _ = ev_dev.score(kern_dev.astype(np.float32))
        print(f"  SHIPPED kernel @gain {GAIN[line]}: pds_l1 {sk['pds_l1']:.5f} "
              f"cos {sk['pds_cosine']:.5f} mae {sk['mae']:.5f} "
              f"disp {sk['dispersion_ratio']:.3f} calls {sk['mean_pred_calls']:.0f}",
              flush=True)
        kern_err = np.abs(kern_dev - d.delta[dev]).mean(1)

        rows = []
        for basis in BASES:
            for rank in RANKS:
                m = fit_bilinear(d, tr, rank=rank, ridge=0.1, basis=basis, prior=prior)
                pv, pdv = m.predict(val), m.predict(dev)
                sv, _ = ev_val.score(pv)
                sd_, _ = ev_dev.score(pdv)
                err = np.abs(pdv - d.delta[dev]).mean(1)
                cov = m.coverage(dev)
                rows.append({
                    "basis": basis, "rank_requested": rank, "rank_effective": m.rank,
                    "val": {"pds_l1": float(sv["pds_l1"]), "mae": float(sv["mae"]),
                            "direction": float(sv["direction_at_de_proxy"])},
                    "dev": {k: float(sd_[k]) for k in KEYS},
                    "beats_mean_all_three": bool(
                        sd_["pds_l1"] > gates["pds_l1"] and sd_["mae"] < gates["mae"]
                        and sd_["direction_at_de_proxy"] > gates["dir"]),
                    "err_corr_with_kernel": float(np.corrcoef(err, kern_err)[0, 1]),
                    "targets_without_embedding": int((cov == 0).sum()),
                    "audit": m.audit,
                })
                r = rows[-1]
                print(f"  {basis:<6} K={rank:<4}(eff {m.rank:<4}) "
                      f"dev pds_l1 {sd_['pds_l1']:.5f} cos {sd_['pds_cosine']:.5f} "
                      f"mae {sd_['mae']:.5f} dir {sd_['direction_at_de_proxy']:.5f} "
                      f"disp {sd_['dispersion_ratio']:.3f} "
                      f"calls {sd_['mean_pred_calls']:.0f} "
                      f"ovlp {sd_['des_overlap_proxy']:.5f} "
                      f"[{'3 gates' if r['beats_mean_all_three'] else 'fails gate'}] "
                      f"errcorr {r['err_corr_with_kernel']:.3f}", flush=True)

        best = max(rows, key=lambda r: r["dev"]["pds_l1"])
        print(f"\n  >> best bilinear: {best['basis']} K={best['rank_requested']} "
              f"dev pds_l1 {best['dev']['pds_l1']:.5f} (kernel {sk['pds_l1']:.5f})")
        print(f"  >> dispersion: best bilinear {best['dev']['dispersion_ratio']:.3f} vs "
              f"kernel {sk['dispersion_ratio']:.3f} vs truth "
              f"{truth['dispersion_ratio']:.3f}")
        print(f"  >> calls: best bilinear {best['dev']['mean_pred_calls']:.0f} vs kernel "
              f"{sk['mean_pred_calls']:.0f} vs truth {truth['mean_pred_calls']:.0f}")
        print(f"  >> error correlation with the kernel model: "
              f"{best['err_corr_with_kernel']:.3f}")
        out["lines"][line] = {
            "gates_dev": gates,
            "truth_dev": {k: float(truth[k]) for k in KEYS},
            "kernel_shipped_dev": {k: float(sk[k]) for k in KEYS},
            "rows": rows, "best_by_dev_pds": best}

    os.makedirs("outputs", exist_ok=True)
    json.dump(out, open("outputs/bilinear.json", "w"), indent=2, default=float)
    print("\nwrote outputs/bilinear.json")


if __name__ == "__main__":
    main()
