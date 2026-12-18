# Phase 3.0 | Experiments

Written for: the MED-01 modelling team and anyone auditing the selection procedure.

Run `run_20261218T103835Z`. Read `PHASE30_ERROR_ANALYSIS.md` first — the priority
order below comes from it. Every selection number on this page is measured on
**training folds** (hyperparameters, stacking weights) or on the **validation
partition** (the correction only). Development appears on this page only where a
section is explicitly marked as *reported, not selected on*.

---

## 1. What each component is allowed to see

| Component | Partition it may read | Enforced by |
|---|---|---|
| Feature map, PCA basis, every family fit | train (fold-local) | `Geometry` built from fold rows; `tests/test_phase30.py::test_out_of_fold_fits_cannot_see_held_out_or_future_rows` poisons all non-training rows and asserts identical output |
| Kernel and neural hyperparameters | train, 3-fold out-of-fold | `FoldCache` is built from training rows only |
| Stacking weights | train, 3-fold out-of-fold | `accumulate` / `score_candidates` consume stored OOF matrices |
| Deviation-gain correction | validation | `choose_correction`, called once, after the mixture is frozen |
| Uncertainty calibrator | calib | fitted in the worker's calibration stage; `calib` is unused elsewhere in Stage 1 |
| Development | scored once, after `model.pt` is on disk | the worker writes the checkpoint before it constructs the dev `Evaluator` |
| **final** | **never** | not loaded by `run_phase30.py` |

Prediction never uses a ground-truth response magnitude as a feature; the
magnitude-aware correction in §6 uses the *predicted* deviation and a training-only
scale constant (`stack.observed_scale`).

## 2. Computational budget, declared before the run

| Stage | Budget | Measured cost (K562 / RPE1) |
|---|---|---|
| Baseline out-of-fold diagnosis | 3 folds × 5 families | 12.9 s / 14.6 s |
| Kernel search (Optuna TPE) | 60 trials × 3 folds | 42.8 s / 55.2 s |
| Neural search (predeclared grid) | 8 points × 3 folds | 37.0 s / 47.3 s |
| Tuned out-of-fold pass | 3 folds × 5 families | 9.4 s / 12.2 s |
| Stacking candidate scoring | 80 rules × 3 folds | ~35 s / ~45 s |
| Final fit | 1 | 1.72 s / 2.12 s |
| Seed repeats | 3 | ~21 s / ~25 s |

Whole pipeline: **under six minutes per cell line on one CPU thread**, peak
resident 1.0 GB. The split is deliberate: the kernel needs no model refit, so its
geometry is cached once per fold and several hundred trials are affordable; the
neural family needs a refit per point, so it walks a small declared grid instead of
a sampler. Nothing is brute-forced.

## 3. Selection rule, declared before any result was read

Identical to Phase 2.7's, so the two cycles are comparable:

- **Admissible** if cosine PDS beats both Perturbation-Mean and Ridge-Linear *and*
  MAE beats both.
- **Utility** = `pds_cosine + des_offtarget_proxy + (1 − mae / mae_mean)`.
- Among admissible candidates, maximise utility; if none is admissible, maximise
  utility over all and record `passed_filter: false`.

One correction from Phase 2.7 was fixed: the admissibility gate now applies to the
**delivered predictor** (stacking choice and correction), not to an individual
family during hyperparameter search. A member is not required to beat the baselines
on its own — only the model we ship is. Phase 2.7 applied the gate inconsistently
across its two search stages.

## 4. Kernel hyperparameter search

Six constants of the Phase 2.5 kernel were exposed and searched (`kernel_space` in
`configs/phase30.json`): ridge `alpha`, response weight `resp`, similarity `power`,
the linear/quadratic mix `lin`, the symbol-prior scale `name_scale` and a deviation
`shrink`. Trial 1 is pinned to the frozen Phase 2.7 values, so the first row below
is a true baseline, not a re-implementation.

| | K562 PDS / MAE / off-target | RPE1 PDS / MAE / off-target |
|---|---|---|
| Phase 2.7 constants (trial 1) | 0.59733 / 0.11278 / 0.04683 | 0.58283 / 0.15963 / 0.07369 |
| Best of 60 trials | **0.62790** / 0.11669 / **0.07584** | **0.60823** / 0.16598 / **0.11280** |

Selected parameters:

| | alpha | resp | power | lin | name_scale | shrink |
|---|---:|---:|---:|---:|---:|---:|
| Phase 2.7 | 0.50 | 0.80 | 2.00 | 0.60 | 1.00 | 1.00 |
| K562 | 1.040 | 0.526 | 1.819 | 0.513 | 0.539 | **1.851** |
| RPE1 | 3.069 | 1.497 | 1.093 | 0.945 | 1.593 | **1.893** |

The search found the §1 diagnosis on its own: on both lines the single most
influential parameter is `shrink`, pushed to ~1.85, i.e. the kernel's deviation
from the observed mean nearly doubled. The two lines otherwise want different
kernels — K562 a sharper, more heavily regularised similarity with the name prior
halved; RPE1 a broader, name-prior-heavy kernel. That is consistent with §5 of the
error analysis, where the name prior alone already matches the full RPE1 kernel.

## 5. Neural objective and architecture

Eight declared points, three folds each. Out-of-fold cosine PDS, MAE, off-target
overlap and the utility:

| Point | K562 PDS / MAE / off-target / utility | RPE1 PDS / MAE / off-target / utility |
|---|---|---|
| Phase 2.7 (Huber β.5 + 0.15 cosine, 12 epochs, width 128) | 0.59704 / 0.11392 / 0.00967 / 0.6278 | 0.53529 / 0.15997 / 0.02891 / 0.5831 |
| 30 epochs + cosine LR schedule | 0.59367 / 0.11403 / 0.01178 / 0.6257 | 0.53725 / 0.16037 / 0.03135 / 0.5850 |
| cosine weight 0.40 | 0.61075 / 0.11428 / 0.00884 / 0.6377 | 0.55381 / 0.16087 / 0.02685 / 0.5940 |
| plain MAE loss | 0.58686 / 0.11385 / 0.00686 / 0.6155 | 0.53126 / 0.15973 / 0.02721 / 0.5788 |
| **+ magnitude term 0.10** | **0.61898** / 0.11680 / **0.02851** / **0.6439** | **0.58289** / 0.16651 / **0.05792** / **0.6195** |
| width 256, dropout 0.3, 24 epochs + schedule | 0.59925 / 0.11428 / 0.01163 / 0.6289 | 0.54044 / 0.16079 / 0.03228 / 0.5866 |
| latent dimension 64 | 0.61090 / 0.11400 / 0.00753 / 0.6389 | 0.54003 / 0.16019 / 0.02248 / 0.5800 |
| 5 members, 24 epochs + schedule | 0.59620 / 0.11371 / 0.00936 / 0.6285 | 0.53341 / 0.15974 / 0.02765 / 0.5813 |

Both lines selected the same point, the new **magnitude term**:
`+0.10 · mean|‖pred‖ − ‖target‖|` in the coefficient space, alongside the existing
Huber and cosine terms. It is the only change that moves RPE1's neural PDS
materially (0.535 → 0.583, and off-target overlap 0.029 → 0.058). Everything
asked for in the brief was tested and most of it did nothing:

- **Longer training, LR scheduling, more members, wider layers, more dropout:
  no effect or slightly negative.** The model is not capacity-limited or
  under-trained; §6 of the error analysis predicted this.
- **Plain MAE is worse than Huber on every metric.** Keep Huber.
- **Raising the cosine weight helps** (directional similarity), which is
  consistent with the objective being the thing that matters.
- **A wider latent space (64) helps K562 slightly and hurts RPE1**, matching the
  reconstruction-floor result: the basis is not the constraint.

The pattern is unambiguous — on this problem the *loss* is the lever and the
architecture is not.

## 6. Corrections, selected on validation only

Candidate corrections: `raw`, Phase 2.6's `consensus` and `light_tail`, a uniform
deviation gain over twelve values, and a magnitude-aware gain that scales each row
by `1 + (G−1)·min(‖deviation‖/ν, 1)` with ν the training median response norm.

| | K562 chosen | RPE1 chosen |
|---|---|---|
| Admissibility ceiling on validation MAE | 0.11713 | 0.15948 |
| Selected | `gain_1.10` (val MAE 0.11672) | `raw` (val MAE 0.15864) |
| First rejected gain | `gain_1.25`, val MAE 0.11989 | `gain_1.10`, val MAE 0.16128 |

The MAE gate, not the utility, is what stops the gain. RPE1 needs no extra gain at
all because its tuned kernel already carries `shrink` 1.89.

**Negative result — the magnitude-aware gain is dominated.** At matched validation
MAE the uniform gain is better on both lines (K562: `adaptive_2.20` reaches PDS
0.684 at MAE 0.1385, while `gain_1.85` reaches 0.714 at MAE 0.1367). The
hypothesis — that spending the gain only on responsive targets would buy
discrimination more cheaply — is wrong, because PDS is a *ranking* metric: making
the null rows look more alike removes exactly the contrast that lets a responsive
row win its own comparison. The candidate is kept in the code and in the ablation
table so the negative result stays reproducible, and it is never selected.

`consensus` and `light_tail`, which Phase 2.6 and 2.7 selected between, are both
dominated by `raw` here on every line.

## 7. Stacking

All weights are estimated from stored out-of-fold predictions over training rows.
Candidates: simple average, non-negative least squares on the accumulated normal
equations (plain, simplex-projected and ridge-regularised), the frozen Phase 2.7
weights, each single family, and a 70-point grid over the five-family simplex.

| Rule | K562 PDS / MAE / off-target | RPE1 PDS / MAE / off-target |
|---|---|---|
| Simple average of five | 0.58544 / 0.11223 / 0.02216 | 0.55376 / 0.15735 / 0.04434 |
| NNLS (squared error) | 0.59172 / 0.11132 / 0.03680 | 0.57231 / 0.15647 / 0.05334 |
| NNLS, simplex-projected | 0.61899 / 0.11305 / 0.05831 | 0.58769 / 0.15798 / 0.07801 |
| NNLS, ridge-regularised | 0.59016 / 0.11125 / 0.03471 | 0.57099 / 0.15644 / 0.05085 |
| Phase 2.7 fixed 0.1/0.8/0.1 | 0.62185 / 0.11377 / 0.06276 | 0.60105 / 0.16120 / 0.09598 |
| Kernel alone | 0.62790 / 0.11669 / 0.07584 | 0.60823 / 0.16598 / 0.11280 |
| MLP alone | 0.61898 / 0.11680 / 0.02851 | 0.58289 / 0.16651 / 0.05792 |
| XGBoost alone | 0.53021 / 0.11448 / 0.00819 | 0.51582 / 0.16030 / 0.01482 |
| **Selected: 0.25 MLP + 0.75 kernel** | **0.62796** / 0.11353 / 0.06065 | **0.60753** / 0.16090 / 0.09271 |

Three things to take from this table.

- **Squared-error stacking is the wrong objective here and the numbers say so.**
  NNLS weights sum to 0.71 on both lines — it shrinks the mixture further — and it
  spends mass on XGBoost (0.03 K562, 0.20 RPE1) and PLS (0.10, 0.00) while giving
  the kernel only 0.52 and 0.44. Its out-of-fold PDS is 0.036 and 0.035 *below*
  the selected convex mixture. Least squares re-introduces exactly the shrinkage
  §1 identified as the main defect. We report it because the brief asked for it,
  and we do not ship it.
- **The cross-fitted search, now able to express them, dropped XGBoost, reduced-rank
  ridge and PLS on both lines** — the conclusion §2 of the error analysis predicted
  and that Phase 2.7's constrained grid could not reach.
- **Both lines chose the same architecture independently.** That was not imposed.

## 8. Multi-output regression challengers

Reduced-rank ridge and PLS were fitted in every fold and scored as members. Both
generalise (PDS 0.55 and 0.52, above Perturbation-Mean) and neither is retained:
their residuals correlate 0.994 with each other and 0.977–0.981 with the MLP's, so
they add no diversity, and the cross-fitted selection gave them zero weight on both
lines. Extra Trees was not run: with XGBoost's residual at 0.985 against the
Perturbation-Mean baseline, another axis-aligned tree ensemble on the same 36
features is not a promising use of the budget. That is a judgement, not a
measurement, and it is the one family in the brief left untested.

## 9. Uncertainty

Six estimators, all computed without reading any held-out label, compared on the
`calib` partition (where the calibrator is fitted) and reported on development.
Spearman ρ against per-row absolute error, with ρ against the true response
magnitude alongside so magnitude re-discovery stays visible.

| Estimator | K562 ρ(error) dev | K562 ρ(magnitude) | RPE1 ρ(error) dev | RPE1 ρ(magnitude) |
|---|---:|---:|---:|---:|
| Bootstrap kernel disagreement (new) | 0.291 | 0.214 | 0.241 | 0.204 |
| Heterogeneous family disagreement | 0.332 | 0.287 | 0.194 | 0.184 |
| Deep-ensemble disagreement | 0.188 | 0.146 | 0.207 | 0.205 |
| MC dropout | 0.142 | 0.121 | 0.179 | 0.202 |
| Coverage distance | −0.196 | −0.176 | −0.233 | −0.213 |
| Predicted magnitude | 0.254 | 0.226 | 0.125 | 0.118 |
| **Calibrated combination (shipped)** | **0.357** | 0.310 | **0.280** | 0.265 |

Against the Phase 2.5 baseline of ρ = +0.274 on K562 calibration for the fitted
risk head, the calibrated combination reaches +0.403 on calibration and +0.357 on
development, and it is now measured on two cell lines instead of one. Two
long-standing problems persist and must stay in the product copy:

- **`distance` is still negatively correlated with error on both lines.** The
  intuitive "far from training data means less reliable" reading remains backwards.
- **Roughly four fifths of the signal is effect-size re-discovery** (ρ(magnitude)
  0.31 of ρ(error) 0.357). It is better than before and it is still advisory.

The new bootstrap estimator — refitting the kernel on 80% row subsamples — is the
best single uncorrelated signal and the reason the combination improved; the old
deep-ensemble spread remains weak, for the reason diagnosed in Phase 2.5 (member
disagreement sits far below the assay noise floor).

## 10. What was not done

- Extra Trees (§8).
- Any change to the five-way partition, the fixed panel, the DE-call procedure or
  the metric definitions — on purpose, so Phase 2.5 through 3.0 stay comparable.
- Any read of the `final` partition.
- Cell-level or Wilcoxon DE. The archives cannot support it; the overlap figures
  remain locally estimated proxies, labelled as such everywhere.
