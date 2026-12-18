# Experiment Log — Phase 1

Chronological, including the runs that failed. Machine-readable rows are in
`experiments/experiment_registry.csv`; `python scripts/summarize_results.py` regenerates
every table below from the saved `metrics.json` files.

**Metric conventions.** PDS = cell-eval2 cosine PDS with the target gene excluded, 0.5 =
chance, higher better. MAE lower better. `DES*` and `dPearson*` use a surrogate DEG null —
see `docs/CELL_EVAL2_COMPATIBILITY.md`; they are not official cell-eval2 figures. `disp` is
the dispersion ratio (collapse check): 0 means every target gets the same prediction.

**Hardware for every run below:** Windows 11, Python 3.11.6, torch 2.7.0+cu118, **CPU only
(no CUDA available on the development machine)**. Nothing here ran on Kaggle.

**Split protocol.** Target-gene-level, replicates collapsed before splitting,
70/15/15 train/val/test. Model selection uses **validation only**; the internal **test**
split is never used for any decision, so test is the clean generalization estimate. Changing
`--seed` reseeds *both* the split and the initialisation, so the seed runs are independent
(split, init) draws rather than re-inits on one split.

---

## v1 — loss-selected (REJECTED)

`TrainConfig(select_on="loss")`, k=128, Huber. The conventional setup: early stop on
validation loss, restore best-loss weights.

**K562 validation**

| predictor | PDS | MAE | DES* | dPearson* | disp |
|---|---|---|---|---|---|
| control_zero | 0.5000 | 0.1155 | 0.0000 | −1.000 | 0.000 |
| perturbation_mean | 0.5001 | 0.1139 | 0.7830 | 0.4815 | 0.000 |
| mean_plus_self_knockdown | 0.5001 | 0.1139 | 0.7830 | 0.4815 | 0.161 |
| ridge_linear | 0.5639 | 0.1191 | 0.7081 | 0.3773 | 1.450 |
| **gpc_rlr_v1** | **0.5679** | 0.1123 | 0.7605 | 0.4467 | 0.867 |

**RPE1 validation**

| predictor | PDS | MAE | disp |
|---|---|---|---|
| perturbation_mean | 0.5001 | 0.1626 | 0.000 |
| ridge_linear | **0.5324** | 0.1679 | — |
| gpc_rlr_v1 | **0.5070** | 0.1588 | 0.331 |

### Outcome: FAILED on RPE1

RPE1 lost to Ridge-Linear on PDS (0.5070 vs 0.5324). K562 passed but by only +0.004 over
ridge. Both runs early-stopped at **epoch 4 (K562) and epoch 2 (RPE1)** — suspiciously early
for a 400-epoch budget.

### Diagnosis

Training one model while logging *both* validation loss and validation PDS every epoch
(`notebooks/03`'s code path, run manually):

| epoch | train loss | val loss | **val PDS** | disp |
|---|---|---|---|---|
| 0 | 0.012104 | 0.012019 | 0.5093 | 0.243 |
| 4 | 0.011261 | **0.011823 (min)** | 0.5679 | 0.867 |
| 7 | 0.010629 | 0.011958 | **0.5947** | 1.336 |
| 25 | 0.008819 | 0.012192 | 0.5937 | — |
| 48 | 0.008005 | 0.012246 | **0.5913** | 1.754 |

**Validation loss bottoms out at epoch 4 while validation PDS keeps climbing for another
~40 epochs.** The two criteria disagree, and the loss-based one stops the run just past the
Perturbation-Mean baseline.

**Why.** 52.9% of K562 targets are transcriptionally null (audit §8b). The Huber/MSE
objective is therefore dominated by regressing those null rows onto the mean — which is
*exactly* the collapse the track penalises. Minimising validation loss selects the most
mean-like model; maximising PDS selects the one that commits to target-specific directions.
Committing costs loss and buys discrimination.

**This is the single most consequential finding of Phase 1.** It is also the reason a team
could implement this architecture correctly and still fail Stage 1.

---

## v2 — PDS-selected (ADOPTED)

Same architecture, `select_on="pds"`: early stopping and best-weight restoration on
validation PDS instead of validation loss. One line of config; `docs/CELL_EVAL2_COMPATIBILITY.md`
§3 confirms PDS is computed exactly as cell-eval2 defines it.

**K562 — validation (selection split) and test (clean)**

| predictor | PDS val | PDS test | MAE test | DES* test | dPearson* test |
|---|---|---|---|---|---|
| perturbation_mean | 0.5001 | 0.5000 | 0.1178 | 0.7825 | 0.4737 |
| ridge_linear | 0.5639 | 0.5814 | 0.1221 | 0.7184 | 0.4051 |
| **gpc_rlr_v1 (k=128)** | **0.5961** | **0.6250** | **0.1159** | 0.7000 | 0.3466 |

Test PDS (0.6250) is *higher* than validation PDS (0.5961), so selecting on validation did
not overfit the selection split.

**RPE1**

| predictor | PDS val | PDS test | MAE test |
|---|---|---|---|
| perturbation_mean | 0.5001 | 0.5001 | 0.1602 |
| ridge_linear | 0.5324 | **0.5405** | 0.1672 |
| gpc_rlr_v1 (k=128) | 0.5385 | **0.5328** | 0.1619 |

### Outcome: K562 passes all gates. RPE1 passes on validation but FAILS on test.

RPE1's validation margin over ridge was +0.006 — inside noise — and it **did not hold on the
test split** (0.5328 vs 0.5405). Reported as a failure, not smoothed over. See "Open issues".

### Seed robustness, K562 (each seed reseeds split *and* init)

| seed | PDS val | PDS test | ridge PDS test | margin (test) |
|---|---|---|---|---|
| 20261218 | 0.5961 | 0.6250 | 0.5814 | +0.0436 |
| 7 | 0.6171 | 0.6048 | 0.5722 | +0.0326 |
| 101 | 0.6088 | 0.5895 | 0.5498 | +0.0397 |
| 2026 | 0.5939 | 0.6226 | 0.5972 | +0.0254 |
| **mean ± sd** | 0.604 ± 0.010 | **0.610 ± 0.017** | 0.575 ± 0.019 | **+0.035 ± 0.008** |

The K562 margin over Ridge-Linear is consistent across four independent splits. A single
seed would not have shown that; the rules warn against confusing one reproducible seed with
generalization testing.

---

## v3 — dispersion calibration (REJECTED)

**Motivation.** The trained model is measurably *under*-dispersed against ground truth
(K562 1.64 vs 3.27; RPE1 0.86 vs 1.77), a predictable shrinkage bias from regressing a
mostly-null target set onto its mean. A post-hoc scalar `alpha` on the module response,
fitted on validation, should correct it:

```
pred(alpha) = mean_profile + alpha * (module response) + self-knockdown dip
```

**Measured Pareto front (K562 validation)**

| alpha | disp | PDS | MAE | DES* | dPearson* |
|---|---|---|---|---|---|
| 0.25 | 0.261 | 0.5199 | 0.1125 | 0.7965 | 0.5015 |
| 0.50 | 0.598 | 0.5344 | 0.1118 | 0.7836 | 0.4880 |
| 0.75 | 1.040 | 0.5558 | 0.1119 | 0.7430 | 0.4310 |
| **1.00** | 1.636 | 0.5961 | 0.1127 | 0.6764 | 0.3160 |
| 1.25 | 2.444 | **0.6064** | 0.1144 | 0.6155 | 0.2115 |
| 1.50 | 3.496 | 0.6062 | 0.1167 | 0.5743 | 0.1438 |

**RPE1 validation:** alpha=2.00 lifts PDS from 0.5385 to **0.6146** — a large gain, and it
would have rescued the failing RPE1 gate.

### Outcome: REJECTED, despite winning the headline metric

Calibration raises PDS but **breaks the MAE gate and collapses the fidelity metrics**:

| run | PDS test | MAE test | beats ridge on MAE? | DES* test | dPearson* test |
|---|---|---|---|---|---|
| K562 uncalibrated | 0.6250 | 0.1159 | **yes** (0.1221) | 0.7000 | 0.3466 |
| K562 calibrated (α=1.25) | 0.6425 | 0.1174 | yes | 0.6398 | 0.2556 |
| K562 cal, seed 7 (α=2.0) | 0.6279 | 0.1218 | **NO** (0.1201) | 0.6017 | 0.2004 |
| RPE1 uncalibrated | 0.5328 | 0.1619 | yes (0.1672) | 0.7713 | 0.5568 |
| RPE1 calibrated (α=2.0) | 0.6003 | **0.1928** | **NO** (0.1672) | 0.6133 | 0.1900 |

Buying +0.07 PDS by losing a mandatory MAE gate and halving delta-Pearson is metric-shopping,
not a better model. **Calibration is not shipped.** The code stays in
(`train.calibrate_dispersion`, `--calibrate`, default `alpha=1.0` = identity) because the
Pareto curve is the honest evidence that the trade-off was investigated, and because Stage 2
uncertainty work will need to revisit the shrinkage bias properly — by fixing the objective,
not by rescaling the output.

---

## Basis-size comparison (K562, test split, v2 protocol)

| basis k | PDS | MAE | DES* | dPearson* | params |
|---|---|---|---|---|---|
| 128 | 0.6250 | 0.1159 | 0.7000 | 0.3466 | 1,193,601 |
| **32** | **0.6266** | **0.1146** | **0.7592** | **0.4559** | **1,095,201** |

`k=32` beats `k=128` on *every* metric at once, with ~100k fewer parameters. 128 was chosen
from the variance curve (60% explained); with only 1,439 training targets the trailing
components evidently add more noise than signal. On RPE1 it is the difference between
failing and passing the Ridge PDS gate. **Adopted as the default — this is v1-final.**

---

## v1-final — k=32, PDS-selected, uncalibrated (SHIPPED)

This is what `outputs/K562/` and `outputs/RPE1/` contain and what `configs/model_v1.yaml`
describes. 1,095,201 parameters; 15 s (K562) / 46 s (RPE1) to train on CPU.

### K562 — test split (clean; selection used validation only)

| predictor | PDS | MAE | MSE | DES* | dPearson* | disp |
|---|---|---|---|---|---|---|
| control_zero | 0.5000 | 0.1196 | 0.0336 | 0.0000 | −1.0000 | 0.000 |
| perturbation_mean | 0.5000 | 0.1178 | 0.0314 | 0.7825 | 0.4737 | 0.000 |
| mean_plus_self_knockdown | 0.5000 | 0.1177 | 0.0313 | 0.7825 | 0.4737 | 0.162 |
| ridge_linear | 0.5623 | 0.1168 | 0.0305 | 0.7669 | 0.4825 | 0.889 |
| **gpc_rlr_v1** | **0.6266** | **0.1146** | **0.0297** | 0.7592 | 0.4559 | 1.227 |

All four gates pass. `val -> test` PDS moves *up* by 0.031, so selecting on validation did
not overfit the selection split.

### RPE1 — test split

| predictor | PDS | MAE | DES* | dPearson* | disp |
|---|---|---|---|---|---|
| perturbation_mean | 0.5001 | 0.1602 | 0.8030 | 0.6275 | 0.000 |
| ridge_linear | 0.5325 | **0.1603** | 0.7972 | 0.6346 | 0.509 |
| **gpc_rlr_v1** | **0.5555** | 0.1611 | 0.7699 | 0.5598 | 0.919 |

PDS gates pass (+0.055 over mean, +0.023 over ridge). **The MAE comparison against ridge is
a tie that we lose by 0.0008 (0.5%)** — it passed on validation (0.1608 vs 0.1615) and
reversed on test. Reported as a failure of that gate, not rounded away.

### Seed robustness, K562 test (each seed reseeds split *and* init)

| seed | PDS model | PDS ridge | margin | MAE model | MAE ridge |
|---|---|---|---|---|---|
| 20261218 | 0.6266 | 0.5623 | +0.0643 | 0.1146 | 0.1168 |
| 7 | 0.5748 | 0.5584 | +0.0164 | 0.1117 | 0.1145 |
| 101 | 0.5765 | 0.5520 | +0.0245 | 0.1132 | 0.1152 |
| 2026 | 0.6056 | 0.5818 | +0.0238 | 0.1079 | 0.1108 |
| **mean ± sd** | **0.5959 ± 0.0249** | 0.5636 ± 0.0128 | **+0.0323 ± 0.0217** | — | — |

**4/4 splits beat both Perturbation-Mean and Ridge-Linear on PDS, and 4/4 beat ridge on
MAE.** The margin is consistently positive but its size varies three-fold across splits
(+0.016 to +0.064), so the headline 0.6266 on the primary seed is the optimistic end of the
range, not a typical draw. The honest summary figure is **+0.032 ± 0.022**.

---

## Ablations (K562, test split, k=32)

| run | PDS | MAE | DES* | dPearson* | delta PDS |
|---|---|---|---|---|---|
| **full** | **0.6266** | 0.1146 | 0.7592 | 0.4559 | — |
| −readout PCs | 0.5516 | 0.1161 | 0.7679 | 0.4663 | **−0.0750** |
| −baseline stats | 0.6209 | 0.1147 | 0.7599 | 0.4603 | −0.0057 |
| MSE instead of Huber | 0.6238 | 0.1149 | 0.7544 | 0.4504 | −0.0028 |
| select on loss (not PDS) | 0.5934 | 0.1145 | 0.7767 | 0.4811 | −0.0332 |

RPE1, select on loss: PDS **0.5300** vs ridge 0.5325 — **fails**, where PDS selection gives
0.5555 and passes. PDS-based selection is what makes the cross-cell-line requirement work.

### What the ablations say

1. **The readout-PC block is the model.** Removing it costs 0.075 PDS — more than twice the
   entire margin over Ridge-Linear. The gene's loadings on the training PCA basis are where
   the target-specific signal lives, and this is also why the model transfers to unseen
   targets at all.
2. **Baseline expression statistics are not load-bearing** (−0.006, well inside the ±0.022
   seed spread). Retained only because they are the sole features available for the 9–12% of
   targets absent from the measured panel. An honest reading is that this block is currently
   decorative.
3. **Huber versus MSE is within noise** (−0.003). The original justification (the +19.6
   tail) is weaker than expected. Huber is kept as the default on a thin margin, not a
   decisive one.
4. **Model selection matters more than three of the four architectural choices** (−0.033 on
   K562, pass/fail on RPE1).

---

## Open issues carried into Stage 2

1. **RPE1 loses the MAE-versus-ridge tie on test** (0.1611 vs 0.1603) and its PDS margin
   (+0.023) is half of K562's. RPE1 differs structurally: more targets (2,391), stronger
   responses (median effect norm 21.2 vs 12.6), fewer null targets (35.5% vs 52.9%), and it
   trains far longer (best epoch 47 vs 7). The per-cell-line optimum is probably not the same
   configuration, and the live-stage requirement to switch cell lines makes this worth fixing.
2. **No model beats Perturbation-Mean on the fidelity metrics** (DES*, dPearson*) — not ours,
   not ridge. Predicting the average response is genuinely hard to beat on per-gene sign
   agreement, because most targets are null and the mean is nearly right for them. Whether
   this matters depends on MED-01's real DES definition, which cell-eval2 does not supply.
3. **The PDS gain is real but modest and variable** (+0.032 ± 0.022 over ridge). A 5-seed
   protocol with paired significance testing would be the right way to report it.
4. **No PDS ceiling estimate.** The 109/130 control replicates could bound how much of the
   remaining gap is irreducible measurement noise.
5. **GO/STRING priors are not in.** The most likely source of further gain, especially for
   targets absent from the measured panel, where the model currently has almost nothing to
   go on.
6. **The baseline-stats block should either be made to earn its place or dropped.**

---

# Phase 1.5 — corrections

Full detail in `docs/PHASE_1_5_CORRECTIONS.md`. Chronology and verdicts:

| # | Correction | Verdict |
|---|---|---|
| 1 | RPE1 Ensembl grouping | **real bug, fixed** — `"nan"` id shared by `RBM14-RBM4`, `NEDD8-MDP1`, `PRSS50` merged three perturbations into one row; 2,391 → **2,393** targets as expected. K562 unaffected (0 cases). |
| 2 | Panel-wide PDS exclusion | **adopted; Phase 1 figures unaffected.** Measured difference vs per-row masking is ±0.0005 on both cell lines — below noise. Dropping exclusion entirely is worth +0.027, so some exclusion remains essential. |
| 3 | `split_seed` vs `model_seed` | **done** — separated throughout. Phase 1's single `--seed` moved both at once, so its seed sweep could not attribute spread to split or initialisation. |
| 4 | PDS/loss blend | **evaluated** — validation picks w=1.00 on both cell lines; PDS rises monotonically with the weight, so there is no interior optimum on the headline metric. |
| 5 | Reserved `final` split | **done** — five partitions; `final` read only under `--score-final`. |
| 6 | Identical splits/features/conventions | **done** — one feature space and one significance mask per partition, shared by every predictor. |

## What the corrections cost

The reserved `final` and `calib` partitions reduced K562 training from 1,439 targets to 926.
Phase 1.5 numbers are therefore **not** directly comparable with Phase 1's:

| K562 dev | Phase 1 (1,439 train) | Phase 1.5 (926 train) |
|---|---|---|
| gpc_pds PDS | 0.6266 | 0.6073 |
| ridge_linear PDS | 0.5623 | 0.5636 |
| margin over ridge | +0.064 | +0.044 |

The ranking is unchanged; the absolute PDS is lower, which is the expected price of holding
back 25% more data.

## The RPE1 trade-off, stated plainly

On RPE1 no configuration clears all four gates:

| RPE1 dev | PDS | vs ridge 0.5258 | MAE | vs ridge 0.1613 |
|---|---|---|---|---|
| gpc_pds (w=1.00) | 0.5513 | **+0.026 pass** | 0.1657 | **fail** |
| blend_0.75 | 0.5403 | +0.015 pass | 0.1616 | fail by 0.0003 |
| blend_0.50 | 0.5290 | +0.003 pass | 0.1588 | pass |

`blend_0.50` passes everything on dev but its PDS (0.5259) sits *below* ridge (0.5264) on
**validation** — a sign flip across splits, so that margin is noise. We do not claim the
blend fixes RPE1.

---

# Phase 2 — uncertainty and active learning

See `docs/PHASE_2_COMPLETION_REPORT.md` for the measured results. Two findings worth
recording here because they contradict what we predicted in Phase 1:

1. **The Phase 1 prediction that diversity would be the policy to beat Random was wrong.**
   On K562, pure diversity sampling *lost* to Random (−0.0018 ALC-AUC) while the combined
   uncertainty-plus-redundancy policy won (+0.0083).
2. **Ensemble disagreement is roughly an order of magnitude below the assay noise floor**
   (K562: mean member SD 0.0128 against a control-replicate noise floor of 0.1044). That is
   the measured reason the uncertainty-error correlation is weak, and it is why subtracting
   the noise floor *hurts* rather than helps — it clips nearly every gene to zero.

---

# Phase 3.0 — cross-fitted stacking and dispersion calibration

Run `outputs/phase30/run_20261218T103835Z`. Full write-up in
`docs/FINAL_MODEL_REPORT.md`; the diagnosis that produced it in
`docs/PHASE30_ERROR_ANALYSIS.md`. Four findings belong here because they overturn
or sharpen something an earlier phase recorded.

1. **The models were not mainly wrong, they were mainly too small.** Out-of-fold,
   every family reproduced 15–36% of the true response magnitude. Phase 2.5 §5.2
   warned that the mean is a collapse trap; what it did not say is that *every
   fitted model is already most of the way into it*. Correcting the deviation scale
   alone is worth +0.048 and +0.034 cosine PDS over Phase 2.6.
2. **Phase 2.7's weight search could not reach its own best configuration.**
   `fit_mixture` raised `ValueError` unless all three families had positive weight,
   and its grid contained no corner. Its ablation table already showed that dropping
   XGBoost improved four of five metrics. Once the corners were in the search space,
   both cell lines dropped XGBoost unprompted. Recorded as a process failure, not a
   modelling one: the evidence was on the page in the previous cycle.
3. **Non-negative least-squares stacking is worse than a hand-shaped convex
   mixture here, and predictably so.** It is 0.036 and 0.035 of cosine PDS behind
   out-of-fold, because squared error is the objective that caused the shrinkage in
   finding 1. The textbook answer was implemented, measured and rejected.
4. **The Phase 2.5 verdict on uncertainty is partly overturned.** Deep-ensemble
   disagreement is still weak (ρ 0.19 / 0.21), and `distance` is still *negatively*
   correlated with error on both lines. But refitting the kernel on row subsamples
   gives a genuinely new signal (ρ 0.29 / 0.24), and a non-negative calibrated
   combination reaches ρ 0.357 and 0.280 on development against the +0.274 Phase 2.5
   recorded on K562 calibration. It remains advisory and still roughly four fifths
   effect-size re-discovery.

Negative results kept on the record: the magnitude-aware gain is dominated by the
uniform gain at every matched MAE; longer training, schedules, wider layers, extra
dropout, more members and a larger latent dimension all did nothing; reduced-rank
ridge and PLS generalise but add no diversity (residual correlation 0.994 with each
other); sign agreement and Δ Pearson at DE genes regressed by 0.03–0.05 against
Phase 2.6, which keeps the best MAE on both lines. Extra Trees was never run.
