# Final model report — MED-01 Stage 1

Written for: whoever decides what gets frozen for submission, and the Stage 2
inference and dashboard team.

Run `run_20261218T103835Z` · K562 and RPE1 · development panels · cell-eval2 0.22.0
· split seed 20261218 · the `final` partition has never been read.

---

## 1. Decision

**Freeze Phase 3.0 for both cell lines**, on the condition that the submission is
scored primarily on perturbation discrimination and DE-set recovery. Phase 3.0
improves both PDS definitions and both DE-overlap measures on both lines by a
margin ten to twenty times the initialisation spread, and it still clears both
mandatory baselines on MAE. It is worse than Phase 2.6 on MAE and on the two local
fidelity surrogates. That trade is explicit, measured and reversible: the
alternative operating point is one scalar away and is in the repository.

Selected architecture, chosen independently per line by cross-fitted selection and
identical on both: **0.25 × residual MLP + 0.75 × kernel ridge**, tuned per line.
XGBoost, reduced-rank ridge and PLS were offered and given zero weight.

## 2. Previous best against new best

### K562

| | Phase 2.6 (previous best) | Phase 2.7 | **Phase 3.0** | Change vs 2.6 |
|---|---:|---:|---:|---:|
| PDS cosine ↑ | 0.61962 | 0.60929 | **0.66749** | **+0.04787** |
| PDS L1 ↑ | 0.56317 | 0.58159 | **0.61233** | **+0.04916** |
| DE overlap proxy ↑ | 0.10270 | 0.11223 | **0.14396** | **+0.04126** |
| DE off-target proxy ↑ | 0.02728 | 0.03866 | **0.07504** | **+0.04776** |
| MAE ↓ | **0.10735** | 0.10864 | 0.11248 | +0.00513 |
| Sign surrogate ↑ | **0.79864** | 0.79862 | 0.75879 | −0.03984 |
| Δ Pearson surrogate ↑ | **0.53796** | 0.53934 | 0.48620 | −0.05176 |
| Dispersion (truth = 3.69) | 1.097 | 1.102 | **2.046** | +0.949 |

### RPE1

| | Phase 2.6 (previous best) | Phase 2.7 | **Phase 3.0** | Change vs 2.6 |
|---|---:|---:|---:|---:|
| PDS cosine ↑ | 0.58172 | 0.57678 | **0.61584** | **+0.03412** |
| PDS L1 ↑ | 0.59402 | 0.58455 | **0.61762** | **+0.02361** |
| DE overlap proxy ↑ | 0.11657 | 0.09829 | **0.13296** | **+0.01639** |
| DE off-target proxy ↑ | 0.09472 | 0.08025 | **0.12460** | **+0.02988** |
| MAE ↓ | **0.15670** | 0.15515 | 0.15967 | +0.00297 |
| Sign surrogate ↑ | **0.80879** | 0.80185 | 0.77898 | −0.02981 |
| Δ Pearson surrogate ↑ | 0.64157 | **0.64167** | 0.60051 | −0.04106 |
| Dispersion (truth = 1.84) | 0.662 | 0.608 | **1.013** | +0.351 |

Mandatory baselines, for the record: Perturbation-Mean scores exactly 0.5 on both
PDS measures with MAE 0.11260 (K562) and 0.16123 (RPE1); Ridge-Linear scores
0.56672 / 0.11298 and 0.52741 / 0.16062. **Phase 3.0 strictly beats both on both
PDS definitions, both overlap measures and MAE on both cell lines.** Objectives 1
and 2 of the brief are met.

## 3. What actually improved, and why

1. **Dispersion calibration (the whole story).** Out-of-fold, every family
   reproduced only 15–36% of the true response magnitude. Cosine PDS measures the
   angle of `mean_profile + deviation`, so shrinking the deviation lets the shared
   mean dominate the quantity being scored. Phase 3.0 corrects the deviation scale
   in two places — a tuned kernel `shrink` of ~1.85 and a validation-selected
   deviation gain — and that single change accounts for most of the PDS and overlap
   gain. It is a calibration fix, not metric gaming: the selected model is still
   under-dispersed by about 1.8× against the ground truth on both lines.
2. **A selection rule that can drop a family.** Phase 2.7's weight search *raised
   an error* unless all three families had positive weight, so the configuration
   its own ablation preferred was unreachable. With corners and faces in the
   simplex, both lines dropped XGBoost immediately. Its out-of-fold residual
   correlates +0.985 with the Perturbation-Mean baseline's on both lines — it was
   a shrunken mean predictor with noise.
3. **A magnitude term in the neural objective.** `+0.10·mean|‖pred‖−‖target‖|` was
   the only architectural or objective change out of eight that moved the needle
   (RPE1 neural PDS 0.535 → 0.583). Depth, width, dropout, schedules, more members
   and more epochs did nothing.
4. **Kernel tuning.** +0.031 and +0.025 out-of-fold cosine PDS over the frozen
   constants, from 60 Optuna trials costing under a minute.
5. **Uncertainty.** A new bootstrap-kernel estimator plus a non-negative calibrated
   combination lifts Spearman against held-out error from +0.274 (Phase 2.5, K562
   calibration only) to +0.403 on calibration and +0.357 on development, and is now
   measured on both lines.

## 4. What failed, honestly

- **Squared-error stacking.** NNLS on out-of-fold predictions — the textbook answer
  and the brief's first suggestion — is 0.036 (K562) and 0.035 (RPE1) of cosine PDS
  *worse* than the selected convex mixture. It shrinks the mixture (weights sum to
  0.71) and spends mass on XGBoost and PLS. Least squares reintroduces the exact
  defect we were correcting. Implemented, measured, reported, not shipped.
- **The magnitude-aware gain.** Spending amplification only on targets with a
  predicted effect is dominated by the uniform gain at every matched MAE on both
  lines. PDS is a ranking metric; flattening the null rows removes the contrast a
  responsive row needs to win its own comparison.
- **Fidelity surrogates regressed.** Sign agreement and Δ Pearson at DE genes both
  fall by 0.03–0.05. The cause is mechanical: the Perturbation-Mean profile itself
  predicts sign well (0.760 / 0.796), and moving away from it to gain
  discrimination gives some of that back. Phase 2.6 remains the best model we have
  on those two surrogates and on MAE.
- **Everything in the neural search except the loss.** Reported in
  `PHASE30_ABLATIONS.md` §4–5 rather than quietly dropped.
- **Extra Trees** was never run — the one item in the brief left untested.

## 5. Risks a reviewer will find, stated first

- **The K562 MAE margin over Perturbation-Mean is 0.00012** (0.11248 vs 0.11260).
  The admissibility gate is satisfied, but only just. On a different panel it could
  invert. If an organiser gate requires beating the mean on MAE with headroom,
  switch K562 to `gain_1.00` (PDS 0.65842, MAE 0.11082) — still +0.039 of PDS over
  Phase 2.6 with a 0.0018 MAE margin. One field in `locked.json`.
- **The kernel's margin leans on a gene-symbol spelling heuristic.** On RPE1 the
  name prior alone matches the full kernel out-of-fold (0.578 vs 0.578). This is a
  real signal from gene families and it is not understanding of an unrelated gene.
  Do not ship a confidence number without the grouped-holdout slice.
- **Discrimination is at or below chance on the least responsive third of targets**
  (per-row PDS 0.40–0.43). The margin is earned on responsive targets only.
- **The development panel has been examined across several cycles.** These are not
  fresh blind-split estimates. `final` is untouched and is good for exactly one
  scoring pass.
- **Uncertainty is still ~80% effect-size re-discovery**, and the coverage
  `distance` signal remains *negatively* correlated with error.
- **DES is a proxy.** The archives carry no cell-level or matched Wilcoxon tables,
  so the overlap columns are locally estimated. They must never be presented as an
  official DES score.

## 6. What to freeze for submission

| | Freeze |
|---|---|
| K562 | `checkpoints/phase30/K562/model.pt` — MLP 0.25 / kernel 0.75, correction `gain_1.10`, 4.77 MiB |
| RPE1 | `checkpoints/phase30/RPE1/model.pt` — MLP 0.25 / kernel 0.75, correction `raw`, 4.91 MiB |
| Fallback, fidelity-weighted | Phase 2.6 checkpoints under `outputs/phase26/run_20261218T085512Z/<line>/supervised.pt` — keep reachable, do not delete |
| Baselines | `ZeroBaseline`, `PerturbationMeanBaseline`, `RidgeLinearBaseline` — the bar every claim is measured against |

Both Phase 3.0 checkpoints were reloaded from the frozen location and reproduced
their archived development predictions **bit-exactly** (max absolute difference
0.0, `checkpoints/phase30/verification.json`).

Cost for the live demonstration: fit 1.7 s (K562) and 2.1 s (RPE1) on one CPU
thread; prediction 0.03 s for a full development panel of 309 / 359 targets; peak
resident 1.0 GB during the full pipeline, 0.65 GB at scoring; checkpoint under
5 MiB. The whole cycle, tuning included, is under six minutes per line.

## 7. Where the evidence is

| Question | File |
|---|---|
| Why these experiments | `docs/PHASE30_ERROR_ANALYSIS.md` |
| What was searched, with what budget, under what rule | `docs/PHASE30_EXPERIMENTS.md` |
| Per-component contribution and cost | `docs/PHASE30_ABLATIONS.md` |
| How to load and serve the result | `docs/MODEL_INTEGRATION_GUIDE.md` |
| Machine-readable comparison | `outputs/phase30/run_20261218T103835Z/phase30_comparison.csv` |
| Manifest | `checkpoints/phase30/model_manifest.json` |
| Plots | `gain_tradeoff.png`, `dispersion.png`, `uncertainty_calibration.png` in the run folder |
| Run registry | `docs/EXPERIMENT_REGISTRY.md` |
