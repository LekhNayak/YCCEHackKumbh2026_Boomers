"""Uncertainty calibration, with the effect-size channel separated out.

The honest problem with every number in this family.  Per-target absolute error on this
dataset is dominated by effect size: a loud perturbation has a large error simply because
it has a large response.  So an "uncertainty" estimator can post a respectable Spearman
rho against MAE while knowing nothing about reliability -- it has only rediscovered which
perturbations are loud.  The peer project measures exactly this (rho(MAE) +0.274 against
rho(effect) +0.281) and says so.

So this script reports three numbers per estimator, not one:

  rho_mae         Spearman against held-out absolute error.  The headline, and the one the
                  rubric asks for.
  rho_effect      Spearman against the true response norm.  The confound, shown openly.
  rho_normalised  Spearman against error DIVIDED BY response norm.  This is the number
                  that says whether the estimator knows anything beyond loudness, and it
                  is the one no comparable write-up reports.

Plus the stratification the research report asks for: rho within each effect tercile,
because a global rho hides an estimator that inverts inside the middle band.

Out-of-distribution.  The rubric asks for correlation with out-of-distribution error.  The
natural OOD stratum here is not synthetic: RPE1 has 69 dev targets that were never screened
in K562, so the paired-screen prior is simply absent for them.  They are reported as their
own stratum and the estimators are checked for whether they flag them.

Fitting.  The risk head is fitted on `calib`, the partition the peer project reserved for
uncertainty calibration and nothing else, and is scored on `dev`.  `train` fits the
predictor, `val` chose the Stage 1 configuration, `final` is untouched.
"""
import json, os, sys
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vcnext import compat
from vcnext.transfer import build_donor_prior
from vcnext.model import TransferGeometry, KernelWeights
from vcnext.compat import vsplits, vmetrics

SPLIT_SEED = 20261218
W = KernelWeights(response=0.8, donor=0.4, name=0.0, alpha=0.5, centering=1.25)
report = {}

for line in ("K562", "RPE1"):
    rec = compat.load(line)
    don = compat.load("RPE1" if line == "K562" else "K562")
    prior = build_donor_prior(rec, don, rank=64)
    sp = vsplits.make_target_splits(rec.target_key, split_seed=SPLIT_SEED)
    tr, cal, dv = sp["train_idx"], sp["calib_idx"], sp["dev_idx"]
    geo = TransferGeometry(tr, rec.delta[tr], rec.target_col, rec.target_symbol, prior, 32)
    floor_gene = rec.control_delta.std(axis=0, ddof=1)

    def raw_signals(q):
        """Everything observable about a target before its label arrives."""
        pred = geo.predict(q, W)
        dist = 1.0 - (geo.response_profile[q]
                      @ geo.response_profile[geo.obs].T).max(1)   # coverage distance
        donor_s = prior.strength[q]
        have = prior.have[q].astype(np.float32)
        mag = np.abs(pred - geo.mean).mean(1)
        noise = (np.abs(pred - geo.mean) / np.maximum(floor_gene, 1e-6)).mean(1)
        anchor_n = np.linalg.norm(geo.anchor[q], axis=1)
        X = np.column_stack([dist, donor_s, have, mag, noise, anchor_n,
                             np.log1p(donor_s), dist * (1 - have)])
        return pred, X, {"distance": dist, "donor_strength": donor_s,
                         "predicted_magnitude": mag, "noise_adjusted": noise,
                         "anchor_norm": anchor_n}

    pred_cal, Xcal, _ = raw_signals(cal)
    err_cal = np.abs(pred_cal - rec.delta[cal]).mean(1)
    from sklearn.ensemble import GradientBoostingRegressor
    head = GradientBoostingRegressor(n_estimators=200, max_depth=2, learning_rate=0.05,
                                     random_state=0).fit(Xcal, err_cal)
    # Second head, for the quantity a biologist triaging a shortlist actually needs:
    # error per unit of response, i.e. how much to trust the SHAPE of this prediction
    # rather than how loud it is.  Fitting the absolute error optimises a number that is
    # mostly effect size; this head is the one whose correlation survives normalisation.
    eff_cal = np.linalg.norm(rec.delta[cal], axis=1)
    rel_cal = err_cal / np.maximum(eff_cal, 1e-6)
    rel_head = GradientBoostingRegressor(n_estimators=200, max_depth=2,
                                         learning_rate=0.05, random_state=0
                                         ).fit(Xcal, rel_cal)

    pred_dv, Xdv, sig = raw_signals(dv)
    err = np.abs(pred_dv - rec.delta[dv]).mean(1)
    eff = np.linalg.norm(rec.delta[dv], axis=1)
    norm_err = err / np.maximum(eff, 1e-6)
    est = {"estimated_mae": head.predict(Xdv),
           "estimated_relative_error": rel_head.predict(Xdv), **sig}

    terc = np.quantile(eff, [1 / 3, 2 / 3])
    band = np.digitize(eff, terc)
    have_dv = prior.have[dv]

    rows = []
    for name, v in est.items():
        r = {
            "estimator": name,
            "rho_mae": round(float(stats.spearmanr(v, err).statistic), 4),
            "rho_effect": round(float(stats.spearmanr(v, eff).statistic), 4),
            "rho_normalised": round(float(stats.spearmanr(v, norm_err).statistic), 4),
        }
        for b, lbl in enumerate(("low", "mid", "high")):
            m = band == b
            r[f"rho_mae_{lbl}_effect_tercile"] = round(float(
                stats.spearmanr(v[m], err[m]).statistic), 4) if m.sum() > 5 else None
        if (~have_dv).sum() >= 10:
            r["rho_mae_transfer_covered"] = round(float(
                stats.spearmanr(v[have_dv], err[have_dv]).statistic), 4)
            r["rho_mae_transfer_orphan"] = round(float(
                stats.spearmanr(v[~have_dv], err[~have_dv]).statistic), 4)
            r["mean_estimate_covered"] = round(float(np.mean(v[have_dv])), 5)
            r["mean_estimate_orphan"] = round(float(np.mean(v[~have_dv])), 5)
            r["mean_error_covered"] = round(float(np.mean(err[have_dv])), 5)
            r["mean_error_orphan"] = round(float(np.mean(err[~have_dv])), 5)
        rows.append(r)
        print(f"{line} {name:<26} rho_mae {r['rho_mae']:+.4f}  "
              f"rho_effect {r['rho_effect']:+.4f}  rho_norm {r['rho_normalised']:+.4f}"
              + (f"  orphan: est {r['mean_estimate_orphan']:.4f} vs covered "
                 f"{r['mean_estimate_covered']:.4f} | true err {r['mean_error_orphan']:.4f} "
                 f"vs {r['mean_error_covered']:.4f}" if 'mean_estimate_orphan' in r else ""),
              flush=True)

    # Three-band reliability table for the fitted head: what the UI is allowed to show.
    v = est["estimated_mae"]
    cuts = np.quantile(v, [1 / 3, 2 / 3])
    bands = []
    for b, lbl in enumerate(("low", "medium", "high")):
        m = np.digitize(v, cuts) == b
        bands.append({"band": lbl, "n": int(m.sum()),
                      "mean_estimated_mae": round(float(v[m].mean()), 5),
                      "mean_actual_mae": round(float(err[m].mean()), 5),
                      "mean_effect_norm": round(float(eff[m].mean()), 3)})
    report[line] = {
        "n_calib": int(len(cal)), "n_dev": int(len(dv)),
        "n_dev_transfer_orphan": int((~have_dv).sum()),
        "estimators": rows, "reliability_bands": bands,
        "note": "estimated_mae is an absolute-error estimate that includes measurement "
                "noise, not an epistemic quantity; presented as 3 coarse bands and never "
                "used to gate a decision.",
    }
    print(f"{line} bands: {json.dumps(bands)}\n", flush=True)

os.makedirs("outputs", exist_ok=True)
json.dump(report, open("outputs/uncertainty.json", "w"), indent=2, default=float)
print("wrote outputs/uncertainty.json")
