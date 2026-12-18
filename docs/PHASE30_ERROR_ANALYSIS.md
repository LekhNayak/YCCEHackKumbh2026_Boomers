# Phase 3.0 | Error analysis

Written for: the MED-01 modelling team, before the Stage 2 handoff.

Every number here comes from **out-of-fold predictions over training rows only**
(`outputs/phase30/run_20261218T103835Z/<line>/diagnostics.json`, three folds,
`fold_seed` 1701). No development or final label was read to produce any of it.
The families use the frozen Phase 2.7 parameters, so this is a diagnosis of the
model we actually shipped, not of a new one.

---

## 1. The finding that drove the cycle: every family is under-dispersed

`dispersion` is `mean‖pred − mean_profile‖ / mean‖truth − mean_profile‖`. A value
of 1.0 means the prediction varies across targets as much as the truth does.

| Family (out-of-fold) | K562 dispersion | RPE1 dispersion |
|---|---:|---:|
| Kernel ridge | 0.339 | 0.360 |
| Residual MLP | 0.259 | 0.315 |
| Ridge-Linear | 0.324 | 0.319 |
| Reduced-rank ridge | 0.276 | 0.281 |
| PLS | 0.251 | 0.255 |
| XGBoost | 0.152 | 0.152 |
| Perturbation-Mean | 0.000 | 0.000 |

Each family reproduces between 15% and 36% of the true response magnitude. This
is textbook regression-to-the-mean: every one of them is fitted by minimising a
squared or Huber error, and under uncertainty the error-minimising answer is a
shrunk answer. On this benchmark the shrinkage is severe because more than half
of all targets are biologically null (`docs/INFERENCE_HANDOFF.md` §5.2), so the
mean profile is a very strong attractor.

**Why this costs PDS.** Cosine PDS ranks candidate profiles by the angle between
the prediction and each true profile. The prediction is `mean_profile + deviation`.
The mean profile is shared by every row, so it contributes nothing to
discrimination and everything to the angle. Shrinking the deviation by 3× does not
change its direction, but it does make the shared component dominate the vector
that PDS measures. **Under-dispersion is therefore a calibration defect that PDS
punishes directly, and it is the single largest recoverable loss in the pipeline.**

The development panel confirms the diagnosis independently: the ground-truth row
in `scores.json` has a dispersion of 3.69 on K562 and 1.84 on RPE1, against 1.10
for Phase 2.6 and 1.10 for Phase 2.7.

## 2. XGBoost carries almost no independent information

Pairwise correlation of out-of-fold residuals:

| Pair | K562 | RPE1 |
|---|---:|---:|
| XGBoost vs **Perturbation-Mean** | **+0.985** | **+0.985** |
| XGBoost vs MLP | +0.980 | +0.968 |
| XGBoost vs kernel | +0.933 | +0.928 |
| MLP vs kernel | **+0.926** | **+0.910** |
| Reduced-rank ridge vs PLS | +0.994 | +0.994 |
| Kernel vs Perturbation-Mean | +0.919 | +0.915 |

Two conclusions:

- XGBoost's residual is more similar to the Perturbation-Mean baseline's residual
  than to any model's. It is, to three decimals of correlation, a shrunken mean
  predictor with noise. The Phase 2.7 ablation already showed that removing it
  improved cosine PDS, L1 PDS and both overlap proxies; this explains why.
- The kernel and the MLP are the only genuinely complementary pair, and even they
  share 0.91–0.93 of their residual. Reduced-rank ridge and PLS are the same model
  twice (0.994) and both sit inside the span of what the MLP already provides.

**Phase 2.7 could not act on this.** Its weight search raised `ValueError` unless
all three families had strictly positive weight (`fit_mixture`, "Every full model
must contain all three families"), and its grid contained no corner or two-family
point. The configuration its own ablation showed to be better was outside the
search space. Phase 3.0 removes that constraint.

## 3. Discrimination exists only on the responsive third of targets

Per-row PDS averaged inside fixed terciles of true response magnitude:

| Family | K562 low / mid / high | RPE1 low / mid / high |
|---|---|---|
| Kernel ridge | 0.430 / 0.586 / **0.754** | 0.402 / 0.572 / **0.760** |
| Residual MLP | 0.500 / 0.560 / 0.695 | 0.413 / 0.502 / 0.686 |
| XGBoost | 0.365 / 0.504 / 0.695 | 0.381 / 0.479 / 0.681 |
| Perturbation-Mean | 0.349 / 0.471 / 0.665 | 0.375 / 0.471 / 0.649 |

Every model is at or **below chance** on the low-magnitude third, and the kernel is
the worst offender there (0.43 and 0.40) despite being the best overall. The
margin over Perturbation-Mean is earned entirely on responsive targets. Any
product surface that ranks targets must say so: for a null perturbation these
models have no discriminating signal, and reporting one would be dishonest.

This also explains why a magnitude-aware correction looked promising a priori —
and why it failed in practice (see §6 of `PHASE30_EXPERIMENTS.md`).

## 4. Dimensionality reduction is not the bottleneck

Projecting a held-out profile onto the fold's own basis and reconstructing it
gives the error floor of any coefficient-space model:

| | K562 | RPE1 |
|---|---:|---:|
| Oracle reconstruction MAE, rank 32 | 0.09405 | 0.12503 |
| Oracle reconstruction MAE, rank 128 | 0.09120 | 0.12080 |
| Best fitted family, out-of-fold MAE | 0.11278 | 0.15963 |
| Perturbation-Mean, out-of-fold MAE | 0.11638 | 0.16304 |

Rank 32 to rank 128 buys 0.003 of MAE. The gap between the oracle reconstruction
and the best fitted model is 0.019 (K562) and 0.035 (RPE1) — six to ten times
larger. **The basis is not what is limiting us; the map from features to
coefficients is.** Widening the basis was therefore deprioritised, and the budget
went to the objective and to the kernel instead.

## 5. The kernel's margin rests largely on a gene-name heuristic

Out-of-fold cosine PDS with one feature group removed from the kernel:

| Kernel configuration | K562 | RPE1 |
|---|---:|---:|
| Response similarity only | 0.544 | 0.520 |
| Symbol-prefix prior only | 0.578 | **0.578** |
| Both (shipped) | 0.590 | 0.578 |

On RPE1 the spelling heuristic alone equals the full kernel: the measured response
similarity adds nothing. This confirms the warning carried since Phase 2.5
(`docs/PHASE_2_5.md`, `INFERENCE_HANDOFF.md` §6.3). The kernel is the strongest
family we have and a large part of its strength is that gene families share name
prefixes. It is a real, reproducible signal, and it is **not** evidence that the
model understands an unrelated gene. The grouped-holdout machinery in
`challengers.grouped_holdout` exists for exactly this and should gate any
confidence number shown in a UI.

## 6. Where the error comes from, in one line

Not representation (§4), not ensemble aggregation alone (§2), and not overfitting —
every family's out-of-fold MAE sits within 2% of the Perturbation-Mean baseline's,
which is the signature of **systematic underfitting with correct shrinkage**. The
error is dominated by predictions that are directionally useful and far too small,
on top of a selection rule that could not express the better mixture.

Phase 3.0 therefore prioritised, in this order:

1. Recalibrate the deviation scale (§1) — the largest single lever.
2. Let the cross-fitted selection drop a family (§2).
3. Tune the kernel, which is the family that actually carries the signal (§5).
4. Give the neural objective an explicit magnitude term (§1).
5. Leave the basis alone (§4).

`PHASE30_EXPERIMENTS.md` reports what each of those returned, including the parts
that did not work.
