"""Diagnostics for the three field-wide failure modes VCC 2026 identified.

The 2026 wrap-up reports that even winning entries (a) over-call differentially expressed
genes by an order of magnitude (real median 22-44 per target; entries 122-4,200), and
(b) produce predictions that are far less cell-line-specific than reality (cross-line
cosine 0.77-0.89 predicted vs 0.55 real).  Team UiO's gap analysis additionally attributes
37% of its distance to first place to *sizing* -- effect magnitude and direction -- which
is what motivated FlowState's split into strength / direction / magnitude heads.

None of those are things this project has measured about itself.  This script does, on the
same `dev` partitions every other number is reported on.  It writes
outputs/vcc2026_diagnostics.json and prints a summary.

E1  DEG over-calling    -- how many genes do we call moved, against how many really move?
E2  Cross-line specificity -- cosine(pred_K562, pred_RPE1) vs cosine(true, true), same gene.
                            This is the diagnostic that can INCRIMINATE a paired screen:
                            if the prior makes both lines' predictions converge, we are
                            manufacturing the field's exact failure mode.
E3  Sizing vs direction -- give the model a perfect-magnitude oracle, then a perfect-sign
                            oracle, and see which one it would rather have.
E4  Default-to-zero gate -- CellularAI's winning shrinkage, tested post hoc as a sweep.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vcnext import compat                                       # noqa: E402
from vcnext.compat import vsplits, vmetrics                     # noqa: E402
from vcnext.transfer import build_donor_prior                   # noqa: E402
from vcnext.model import TransferGeometry, KernelWeights        # noqa: E402
from vcnext.evalx import null_floor_mask, score_block           # noqa: E402

SPLIT_SEED = 20261218
W = KernelWeights(response=0.8, donor=0.4, name=0.0, alpha=0.5, centering=1.25)
OUT = {}

fits = {}
for line in ("K562", "RPE1"):
    rec = compat.load(line)
    don = compat.load("RPE1" if line == "K562" else "K562")
    prior = build_donor_prior(rec, don, rank=64)
    sp = vsplits.make_target_splits(rec.target_key, split_seed=SPLIT_SEED)
    tr, dv = sp["train_idx"], sp["dev_idx"]
    g = TransferGeometry(tr, rec.delta[tr], rec.target_col, rec.target_symbol,
                         prior=prior, rank=32)
    pred = g.predict(dv, W)
    true = rec.delta[dv]
    sig = vmetrics.significant_gene_mask(true, rec.control_delta)
    fits[line] = dict(rec=rec, prior=prior, g=g, dv=dv, pred=pred, true=true, sig=sig,
                      mean=np.broadcast_to(g.mean, true.shape).copy())
    print(f"{line}: fitted on {len(tr)} train rows, scoring {len(dv)} dev rows", flush=True)

# ---------------------------------------------------------------- E1 DEG over-calling
print("\n=== E1  DEG over-calling (VCC 2026: real median 22-44, entries 122-4,200) ===")
e1 = {}
for line, f in fits.items():
    true, pred, ctrl = f["true"], f["pred"], f["rec"].control_delta
    # A gene is "called moved" if it clears the same control-derived threshold the truth
    # is judged by -- the per-gene 95th percentile of |control deviation|.
    thr = np.percentile(np.abs(ctrl), 95, axis=0)
    real = (np.abs(true) > thr).sum(1)
    called = (np.abs(pred) > thr).sum(1)
    mean_called = (np.abs(f["mean"]) > thr).sum(1)
    e1[line] = {"real_median": int(np.median(real)),
                "real_mean": round(float(real.mean()), 1),
                "predicted_median": int(np.median(called)),
                "predicted_mean": round(float(called.mean()), 1),
                "perturbation_mean_baseline_median": int(np.median(mean_called)),
                "overcall_ratio_median": round(float(np.median(called) / max(np.median(real), 1)), 2),
                "panel_genes": int(true.shape[1])}
    print(f"  {line}: real median {e1[line]['real_median']:>4} | "
          f"we call {e1[line]['predicted_median']:>4} | "
          f"ratio {e1[line]['overcall_ratio_median']:>5}x | "
          f"(perturbation-mean baseline calls {e1[line]['perturbation_mean_baseline_median']})")
OUT["E1_deg_overcalling"] = e1

# ------------------------------------------------- E2 cross-line specificity (the risk)
print("\n=== E2  Cross-line specificity (VCC 2026: 0.77-0.89 predicted vs 0.55 real) ===")
K, R = fits["K562"], fits["RPE1"]
panel = np.intersect1d(K["rec"].gene_ensg, R["rec"].gene_ensg)
kc = np.array([{g: i for i, g in enumerate(K["rec"].gene_ensg)}[g] for g in panel])
rc = np.array([{g: i for i, g in enumerate(R["rec"].gene_ensg)}[g] for g in panel])
kt = {t: i for i, t in enumerate(K["rec"].target_key[K["dv"]])}
rt = {t: i for i, t in enumerate(R["rec"].target_key[R["dv"]])}
shared = sorted(set(kt) & set(rt))
ki = np.array([kt[t] for t in shared]); ri = np.array([rt[t] for t in shared])


def _cos(a, b):
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-9)
    return (a * b).sum(1)


e2 = {"n_shared_dev_targets": len(shared), "shared_panel_genes": int(len(panel))}
if len(shared) >= 10:
    cos_pred = _cos(K["pred"][np.ix_(ki, kc)], R["pred"][np.ix_(ri, rc)])
    cos_true = _cos(K["true"][np.ix_(ki, kc)], R["true"][np.ix_(ri, rc)])
    cos_mean = _cos(K["mean"][np.ix_(ki, kc)], R["mean"][np.ix_(ri, rc)])
    e2.update(predicted_cross_line_cosine=round(float(cos_pred.mean()), 4),
              true_cross_line_cosine=round(float(cos_true.mean()), 4),
              perturbation_mean_cross_line_cosine=round(float(cos_mean.mean()), 4),
              excess_similarity=round(float(cos_pred.mean() - cos_true.mean()), 4),
              field_reference_predicted="0.77-0.89", field_reference_true="0.55")
    print(f"  shared dev targets: {len(shared)}  |  shared panel: {len(panel)} genes")
    print(f"  predicted cross-line cosine {cos_pred.mean():.4f}")
    print(f"  TRUE      cross-line cosine {cos_true.mean():.4f}")
    print(f"  perturbation-mean baseline  {cos_mean.mean():.4f}")
    print(f"  excess similarity (pred - true): {cos_pred.mean() - cos_true.mean():+.4f}"
          f"   [field-wide: +0.22 to +0.34]")
OUT["E2_cross_line_specificity"] = e2

# ------------------------------------------------------------ E3 sizing vs direction
print("\n=== E3  Sizing vs direction (UiO: 37% of gap to 1st was effect size) ===")
e3 = {}
for line, f in fits.items():
    pred, true, sig = f["pred"], f["true"], f["sig"]
    tc = f["rec"].target_col[f["dv"]]
    base = vmetrics.mae(pred, true)
    # Oracle A: keep our direction, take the true magnitude.
    oracle_mag = np.sign(pred) * np.abs(true)
    # Oracle B: keep our magnitude, take the true direction.
    oracle_dir = np.sign(true) * np.abs(pred)
    mae_mag = vmetrics.mae(oracle_mag, true)
    mae_dir = vmetrics.mae(oracle_dir, true)
    signacc = float((np.sign(pred)[sig] == np.sign(true)[sig]).mean()) if sig.any() else float("nan")
    # Global scale: is the model systematically too loud or too quiet?
    scale = float(np.linalg.norm(pred, axis=1).mean() / np.linalg.norm(true, axis=1).mean())
    pds_mag = vmetrics.perturbation_discrimination_score(
        oracle_mag, true, tc, "l1", exclusion="panel")["pds"]
    pds_dir = vmetrics.perturbation_discrimination_score(
        oracle_dir, true, tc, "l1", exclusion="panel")["pds"]
    pds_base = vmetrics.perturbation_discrimination_score(
        pred, true, tc, "l1", exclusion="panel")["pds"]
    e3[line] = {"mae": round(base, 5),
                "mae_with_true_magnitude": round(mae_mag, 5),
                "mae_with_true_direction": round(mae_dir, 5),
                "mae_gain_from_perfect_magnitude": round(base - mae_mag, 5),
                "mae_gain_from_perfect_direction": round(base - mae_dir, 5),
                "pds_l1": round(pds_base, 5),
                "pds_with_true_magnitude": round(pds_mag, 5),
                "pds_with_true_direction": round(pds_dir, 5),
                "sign_accuracy_on_significant_genes": round(signacc, 4),
                "predicted_over_true_norm_ratio": round(scale, 4)}
    print(f"  {line}: MAE {base:.5f} -> {mae_mag:.5f} with perfect MAGNITUDE "
          f"(gain {base - mae_mag:+.5f}) | -> {mae_dir:.5f} with perfect DIRECTION "
          f"(gain {base - mae_dir:+.5f})")
    print(f"        sign accuracy on DE genes {signacc:.3f} | "
          f"predicted/true response norm {scale:.3f}")
OUT["E3_sizing_vs_direction"] = e3

# -------------------------------------------------------- E4 default-to-zero gating
print("\n=== E4  Default-to-zero gating (CellularAI's winning shrinkage), post hoc ===")
e4 = {}
for line, f in fits.items():
    pred, true, sig = f["pred"], f["true"], f["sig"]
    tc = f["rec"].target_col[f["dv"]]
    rows = []
    for q in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        if q == 0.0:
            p = pred
        else:
            thr = np.quantile(np.abs(pred), q, axis=1, keepdims=True)
            p = np.where(np.abs(pred) < thr, 0.0, pred).astype(np.float32)
        rows.append({"gate_quantile": q,
                     "pds_l1": round(vmetrics.perturbation_discrimination_score(
                         p, true, tc, "l1", exclusion="panel")["pds"], 5),
                     "mae": round(vmetrics.mae(p, true), 5),
                     "des_surrogate": round(vmetrics.de_score(
                         p, true, sig, tc)["des_surrogate"], 5)})
    e4[line] = rows
    print(f"  {line}:")
    for r in rows:
        print(f"    zero below q={r['gate_quantile']:.1f}  pds_l1 {r['pds_l1']:.5f}  "
              f"mae {r['mae']:.5f}  des {r['des_surrogate']:.5f}")
OUT["E4_zero_gating"] = e4

os.makedirs("outputs", exist_ok=True)
with open("outputs/vcc2026_diagnostics.json", "w") as fh:
    json.dump(OUT, fh, indent=2)
print("\nwrote outputs/vcc2026_diagnostics.json")
