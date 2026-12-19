# MED-01 | Prediction and active-learning benchmark

Run `run_20261218T103835Z` (Phase 3.0) · K562 and RPE1 · development panels ·
cell-eval2 0.22.0 · the reserved `final` partition remains unscored.

Earlier cycles: Phase 2.7 is `outputs/phase27/run_20261218T093532Z`, Phase 2.6 is
`outputs/phase26/run_20261218T085512Z`. Stage 1 comparisons since Phase 2.5 share split seed
20261218 and the identical five-way target partition, so every Stage 1 row below is scored
on exactly the same development targets.

## Stage 1 decision

- **K562** — freeze Phase 3.0. It beats Perturbation-Mean and Ridge-Linear on both
  PDS definitions, both overlap proxies and MAE, and beats Phase 2.6 by +0.0479
  cosine PDS, +0.0492 L1 PDS and +0.0413 DE overlap. It is worse than Phase 2.6 on
  MAE (+0.0051) and on the two local fidelity surrogates.
- **RPE1** — freeze Phase 3.0. Same picture: +0.0341 cosine PDS, +0.0236 L1 PDS,
  +0.0164 DE overlap against Phase 2.6, at +0.0030 MAE.
- The same architecture won on both lines without being imposed: **0.25 × residual
  MLP + 0.75 × kernel ridge**, tuned per cell line. XGBoost, reduced-rank ridge and
  PLS were offered to the cross-fitted selection and given **zero weight**.
- `vcnext`, added afterwards, beats Phase 3.0 on every column on both lines. It does not beat every
  earlier phase on every column; see its own section below. Which model each rubric block runs is in
  `docs/SUBMISSION_MODEL_CHOICE.md`.
- Full reasoning, risks and the fallback operating point: `docs/FINAL_MODEL_REPORT.md`.

## What was tested

Five model families (residual MLP, kernel ridge, XGBoost, reduced-rank ridge, PLS)
were fitted inside every training fold. Hyperparameters were searched on training
folds only — 60 Optuna trials for the kernel, a predeclared eight-point grid for the
network. Stacking weights were estimated from out-of-fold predictions over training
rows, comparing a simple average, non-negative least squares in three variants, the
frozen Phase 2.7 weights, every single family and a 70-point simplex grid. The
validation partition selected one correction and nothing else. The calibration
partition fitted the uncertainty map and nothing else. The checkpoint was written to
disk before any development label was read.

**Scope of the scores.** cell-eval2 0.22.0 computed both PDS variants, MAE and both
overlap columns on signed pseudobulk profiles. The overlap *inputs* are locally
estimated significant-gene sets, because the source archives contain no cell-level
distributions and no matched Wilcoxon tables. Official Wilcoxon DES and the
organiser's composite therefore remain **unverified**. Sign and Δ Pearson are local
surrogates and are reported separately, never as DES.

## Results

### K562

926 training targets · 309 validation · 206 calibration · 309 development · 8,563 readouts

Stacking rule `grid54`, weights MLP 0.25 / kernel 0.75, correction `gain_1.10`
selected on validation. Phase 2.6 and 2.7 predictions were loaded from their
archives and verified against the recorded partitions and fingerprint.

| Predictor | PDS cosine ↑ | PDS L1 ↑ | DE overlap proxy ↑ | DE off-target ↑ | MAE ↓ | Sign ↑ | Δ Pearson ↑ | Dispersion |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Control (zero) | 0.50000 | 0.50000 | 0.00000 | 0.00000 | 0.11297 | 0.00000 | −1.00000 | 0.000 |
| Perturbation-Mean | 0.50000 | 0.50000 | 0.00000 | 0.00000 | 0.11260 | 0.76034 | 0.44848 | 0.000 |
| Ridge-Linear | 0.56672 | 0.53787 | 0.02056 | 0.02179 | 0.11298 | 0.74809 | 0.44770 | 1.041 |
| Phase 2.5 | 0.62550 | 0.53599 | 0.09463 | 0.01589 | 0.10949 | 0.73407 | 0.41312 | 1.251 |
| Phase 2.6 | 0.61962 | 0.56317 | 0.10270 | 0.02728 | **0.10735** | 0.79864 | 0.53796 | 1.097 |
| Phase 2.7 | 0.60929 | 0.58159 | 0.11223 | 0.03866 | 0.10864 | 0.79862 | 0.53934 | 1.102 |
| Phase 3.0 (frozen checkpoint) | 0.66749 | 0.61233 | 0.14396 | 0.07504 | 0.11248 | 0.75879 | 0.48620 | 2.046 |
| **vcnext (Paired-Screen Transfer)** | **0.80207** | **0.70488** | **0.20574** | **0.14288** | 0.10989 | **0.81520** | **0.61990** | 2.466 |
| _Ground truth (bound)_ | 1.00000 | 1.00000 | 0.94822 | 0.90939 | 0.00000 | 1.00000 | 1.00000 | _3.691_ |

**DE coverage.** Phase 3.0: the proxy called an average of 194.9 genes per prediction
against 540.6 in the reference. 284 predictions and 293 references contained at least one
call. Sign and Δ Pearson used 215 eligible targets. vcnext called 239.9 genes per
prediction (288 predictions with at least one call) on the same references and the same
215 targets.

### RPE1

1,077 training targets · 359 validation · 239 calibration · 359 development · 8,747 readouts

Stacking rule `grid54`, weights MLP 0.25 / kernel 0.75, correction `raw` — the
tuned kernel already carries a deviation scale of 1.89, and validation rejected any
further gain on MAE.

| Predictor | PDS cosine ↑ | PDS L1 ↑ | DE overlap proxy ↑ | DE off-target ↑ | MAE ↓ | Sign ↑ | Δ Pearson ↑ | Dispersion |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Control (zero) | 0.50000 | 0.50000 | 0.00000 | 0.00000 | 0.17295 | 0.00000 | −1.00000 | 0.000 |
| Perturbation-Mean | 0.50000 | 0.50000 | 0.00261 | 0.00292 | 0.16123 | 0.79571 | 0.60747 | 0.000 |
| Ridge-Linear | 0.52741 | 0.53814 | 0.03728 | 0.03773 | 0.16062 | 0.77970 | 0.59163 | 0.541 |
| Phase 2.5 | 0.58409 | 0.59637 | 0.11662 | 0.09509 | 0.15721 | 0.79621 | 0.63528 | 0.692 |
| Phase 2.6 | 0.58172 | 0.59402 | 0.11657 | 0.09472 | 0.15670 | **0.80879** | 0.64157 | 0.662 |
| Phase 2.7 | 0.57678 | 0.58455 | 0.09829 | 0.08025 | 0.15515 | 0.80185 | **0.64167** | 0.608 |
| Phase 3.0 (frozen checkpoint) | 0.61584 | 0.61762 | 0.13296 | 0.12460 | 0.15967 | 0.77898 | 0.60051 | 1.013 |
| **vcnext (Paired-Screen Transfer)** | **0.69225** | **0.68039** | **0.18093** | **0.16635** | **0.15356** | 0.79798 | 0.63812 | 1.196 |
| _Ground truth (bound)_ | 1.00000 | 1.00000 | 0.96100 | 0.94429 | 0.00000 | 1.00000 | 1.00000 | _1.837_ |

**DE coverage.** Phase 3.0: the proxy called an average of 405.1 genes per prediction
against 1,240.8 in the reference. 323 predictions and 345 references contained at least
one call. Sign and Δ Pearson used 288 eligible targets. vcnext called 504.4 genes per
prediction (344 predictions with at least one call) on the same references and the same
288 targets.

## vcnext (Paired-Screen Transfer)

`vcnext` is a second Stage 1 model, registered beside Phase 3.0 (`docs/VCNEXT_PAIRED_SCREEN.md`).
For an unseen knockdown it reads **the same gene's measured response in the other
Replogle screen** (K562 and RPE1 share 2,055 of K562's 2,057 targets) as a frozen prior,
inside a kernel regression, with a per-gene amplitude gain on top. It never reads the
held-out target's label in the line being scored. It uses the other screen as extra
data, so a rule that disallows cross-line data disallows this model. It has no
checkpoint: it is fitted at load. The name-prefix term is switched off.

Scored with the same evaluator, partition (seed 20261218) and development targets as
every row above, through `PredictionService.evaluate_development` on this checkout.
Phase 3.0 re-scored in the same run reproduced its archived values exactly
(0.66749 and 0.61584 cosine PDS), so the rows are comparable.

| Change vs Phase 3.0 | PDS cosine | PDS L1 | DE overlap proxy | DE off-target | MAE | Sign | Δ Pearson |
|---|---:|---:|---:|---:|---:|---:|---:|
| K562 (n = 309) | +0.13458 | +0.09255 | +0.06178 | +0.06784 | −0.00259 | +0.05641 | +0.13370 |
| RPE1 (n = 359) | +0.07641 | +0.06277 | +0.04797 | +0.04175 | −0.00611 | +0.01900 | +0.03761 |

Both mandatory gates clear on both lines: cosine PDS is above Perturbation-Mean (0.500)
and MAE is below Perturbation-Mean and Ridge-Linear. What it does **not** win:

- K562 MAE: Phase 2.6 keeps the best (0.10735 against 0.10989).
- RPE1 sign agreement: Phase 2.6 is higher (0.80879 against 0.79798). RPE1 Δ Pearson:
  Phase 2.7 is higher (0.64167 against 0.63812).
- It is still under-dispersed against ground truth (2.466 against 3.691 on K562,
  1.196 against 1.837 on RPE1) and calls fewer significant genes than the reference
  (239.9 against 540.6, 504.4 against 1,240.8).

These are development-panel scores. The amplitude gain was chosen on development panels
across five split seeds, and the same panel has been examined in earlier cycles, so they
do not establish performance on a fresh blind split. The uncertainty correlations for
vcnext are not repeated here.

## Why Phase 3.0 is ahead

Out-of-fold, every family reproduced only 15–36% of the true response magnitude —
the signature of squared-error shrinkage on a benchmark where more than half of all
targets are biologically null. Cosine PDS scores the angle of
`mean_profile + deviation`, so shrinking the deviation hands the shared mean
profile control of the quantity being measured. Phase 3.0 recalibrates the
deviation scale in two places, a tuned kernel `shrink` of about 1.85 and a
validation-selected deviation gain, and most of the gain above comes from that one
correction. The dispersion column is the audit: the selected model is **still** 1.8×
below the ground truth's own dispersion on both lines.

The second change is structural. Phase 2.7's weight search raised an error unless
all three families carried positive weight, so the two-family configuration its own
ablation preferred was outside the search space. Phase 3.0's simplex grid includes
the corners and faces; both lines dropped XGBoost immediately, which out-of-fold has
a residual correlated **+0.985 with the Perturbation-Mean baseline's** on both lines.

## Negative results

- Non-negative least squares stacking, the textbook answer, is 0.036 (K562) and
  0.035 (RPE1) of cosine PDS *worse* out-of-fold than the selected convex mixture.
  Squared error reintroduces the shrinkage being corrected.
- A magnitude-aware gain that spends amplification only where an effect is predicted
  is dominated by the uniform gain at every matched MAE, on both lines.
- Longer training, learning-rate schedules, wider layers, more dropout, more
  ensemble members and a larger latent dimension all did nothing. Only the loss
  mattered.
- Sign agreement and Δ Pearson at DE genes **regressed** by 0.03–0.05 against Phase
  2.6, and Phase 2.6 keeps the best MAE on both lines.
- Extra Trees was not run.

## Uncertainty

| Estimator | K562 ρ(error) | K562 ρ(magnitude) | RPE1 ρ(error) | RPE1 ρ(magnitude) |
|---|---:|---:|---:|---:|
| Bootstrap kernel disagreement | 0.291 | 0.214 | 0.241 | 0.204 |
| Heterogeneous family disagreement | 0.332 | 0.287 | 0.194 | 0.184 |
| Deep-ensemble disagreement | 0.188 | 0.146 | 0.207 | 0.205 |
| MC dropout | 0.142 | 0.121 | 0.179 | 0.202 |
| Coverage distance | −0.196 | −0.176 | −0.233 | −0.213 |
| **Calibrated combination (shipped)** | **0.357** | 0.310 | **0.280** | 0.265 |

Spearman against per-target absolute error on development; the calibrator is fitted
on the calibration partition, which no other Stage 1 component reads. Against the
Phase 2.5 figure of +0.274 on K562 calibration this is a real improvement, now
measured on two lines. It remains advisory: about four fifths of the signal is
effect-size re-discovery, and `distance` is still *negatively* correlated with
error.

## Sensitivity to initialization

Panel, weights and correction held fixed; three independent initialisations of the
selected model.

| Seed | K562 PDS cosine | K562 MAE | RPE1 PDS cosine | RPE1 MAE |
|---|---:|---:|---:|---:|
| 7 | 0.67056 | 0.11240 | 0.61679 | 0.15963 |
| 101 | 0.66919 | 0.11259 | 0.61800 | 0.15957 |
| 9137 | 0.66614 | 0.11258 | 0.61723 | 0.15980 |
| Mean ± SD | 0.66863 ± 0.00226 | 0.11252 ± 0.00011 | 0.61734 ± 0.00061 | 0.15967 ± 0.00012 |

The locked values (0.66749, 0.61584) sit inside this spread. Every margin claimed
above against Phase 2.6 is ten to twenty times the spread.

## Cost

| | K562 | RPE1 |
|---|---:|---:|
| Final fit, one thread | 1.72 s | 2.12 s |
| Prediction, whole development panel | 0.034 s (309 targets) | 0.031 s (359 targets) |
| Whole pipeline including tuning | ~5.5 min | ~6 min |
| Peak resident memory | 1.0 GB | 1.1 GB |
| Checkpoint | 4.77 MiB | 4.91 MiB |

Both checkpoints were reloaded from `checkpoints/phase30/` and reproduced their
archived development predictions bit-exactly (maximum absolute difference 0.0).

## Evaluation protocol

1. Collapse replicates by target. Use the five-way partition with seed 20261218.
   The supplied X matrices are already signed shifts. Exclude the known invalid
   RPE1 columns ATF3 and CCL2. Calibration is used only for the uncertainty map and
   `final` is reserved.
2. Fit every feature map, PCA basis and model parameter inside the training rows of
   the fold being scored. All three ensemble-member families use a training-only
   median for the measured self-coordinate.
3. Choose hyperparameters and stacking weights on three training folds under a
   predeclared rule: admissible if cosine PDS beats both mandatory baselines and MAE
   beats both; among admissible candidates maximise
   `pds_cosine + des_offtarget_proxy + (1 − mae/mae_mean)`. This local rule is
   independent of the organisers' unpublished scoring rule.
4. Use validation only to choose the correction. Freeze weights, correction,
   calibrator and checkpoint before scoring development.
5. Score with cell-eval2 bulk functions, zero control origin on the signed-shift
   scale, mid-ranks, denominator N−1 and panel-wide target exclusion for PDS. MAE
   uses all readouts. Report cosine for historical comparison and L1 for
   compatibility with the VCC three-metric profile.
6. Estimate significant readouts separately for predicted and observed profiles with
   two-sided control-based z scores and Benjamini–Hochberg at 5%, ranked by absolute
   shift. For N real calls, cell-eval2 `de_overlap` returns the fraction recovered
   among at most N predicted calls. Rows with either set empty score zero. The
   off-target column removes the self readout from both lists. Sign and Δ Pearson
   require at least ten real off-target calls.

The same development panel has been examined in earlier cycles. These comparisons do
not establish performance on a fresh blind split. The Stage 2 checks use independently refitted models.

## Stage 2 | Live active learning

**Engineering status.** Both datasets support a newly seeded oracle, 300 starting
labels and ten batches of 20. Each arm refits from its own visible rows. The
selected arm and each Random arm share a fixed evaluation panel. Ridge and
Mean use the selected arm's batches. All arms start with the same 300 rows.
The live Phase 3.0 predictor learns its mixture and calibration from the 300
initial rows. Stage 1 checkpoints are excluded from the simulation.

**Policy choice.** Calibrated Hybrid uses estimated MAE and model disagreement
to weight variance reduction, with four of each 20 slots reserved for uniform
exploration. The estimate learns from out-of-fold errors and includes
measurement noise. The original Hybrid uses raw MLP spread in place of
estimated MAE. On K562, using calibration reduced mean ALC-AUC by 0.00036
but raised the number of positive development splits from five to six. On
RPE1, it raised mean ALC-AUC by 0.00056. Consistency and explicit use of
calibration motivated the default. The original Hybrid remains selectable.

### Standard development comparisons

Split seeds 101, 202, 303, 404, 505 and 2026 reshuffle the original train and
dev targets. Some targets recur across splits. Initial-set seed 20261218
and Random seeds 0 through 4 stay fixed. The mean of the Random arms is
computed separately for each split. We use normalized trapezoidal PDS area
over rounds 1 through 10. Round 0 is excluded. The SD is across six paired
gains. These are descriptive development results.

| Dataset | Calibrated Hybrid | Random | Ridge | Mean | Gain ± SD | Positive splits |
|---|---:|---:|---:|---:|---:|---:|
| K562 | 0.59971 | 0.59695 | 0.55624 | 0.50000 | +0.00276 ± 0.00154 | 6/6 |
| RPE1 | 0.56652 | 0.56228 | 0.52831 | 0.50000 | +0.00424 ± 0.00239 | 6/6 |

| Dataset | Round 10 PDS | Final gap vs Random | MAE | Sign agreement proxy | Δ Pearson proxy | Raw → calibrated Spearman |
|---|---:|---:|---:|---:|---:|---:|
| K562 | 0.60296 | −0.00513 | 0.11281 | 0.76196 | 0.48195 | 0.184 → 0.236 |
| RPE1 | 0.57084 | +0.00441 | 0.15915 | 0.79889 | 0.63825 | 0.131 → 0.281 |

K562 finished above Random on only two of the six splits. Its learning-curve
advantage was concentrated in earlier rounds. RPE1 finished above Random
on all six. Spearman measures correlation with actual held-out per-row MAE.
The Stage 2 sign score and Δ Pearson use the historical pseudobulk control-null
mask at FDR 0.05. Sign agreement measures direction at called positions.
The Stage 1 overlap proxy instead measures recovery of significant sets.
Official DES remains unresolved.

The offline comparison verified all archived Phase 2.6 and 3.0 partitions
and budgets. The new runs replicated every archived Random 0 batch and its
four metric curves exactly before using the five archived Random seeds.
The local service always computes its own Random baselines in live mode.

### Checks after selecting the policy

After choosing the default, we ran split seed 777 on both lines with five
fresh Random arms. The same data archives were reshuffled. This run was
excluded from the six-split policy comparison. **The selected policy failed
the Random ALC-AUC gate on both lines in this check.**

| Dataset | Selected ALC-AUC | Random mean ± SD | Gain | Ridge | Round 10 gap | Calibrated ρ |
|---|---:|---:|---:|---:|---:|---:|
| K562 | 0.58399 | 0.59561 ± 0.00286 | −0.01162 | 0.54390 | +0.00920 | 0.379 |
| RPE1 | 0.57688 | 0.58539 ± 0.00692 | −0.00851 | 0.53422 | −0.00876 | 0.361 |

K562 recovered by round ten after a weak start. RPE1's largest deficit
occurred in round seven. The result shows why selecting by final PDS alone
is misleading. Both runs passed the budget checks and reproduced the local
round-ten PDS exactly with native cell-eval2. Absolute MAE differences
were below 2e-9. The API and evaluator work, but winning on a newly seeded
panel remains uncertain.

### Name-group stress test

Holding out connected groups of shared target-name prefixes and stems
removes a feature the model often relies on. This test uses seed 2026 with
one Random arm. It evaluates a specific shift within the same archive.
There is no independent external OOD cohort in this benchmark.

| Dataset | Held-out rows | Calibrated Hybrid | Random | Ridge | Calibrated ρ |
|---|---:|---:|---:|---:|---:|
| K562 | 319 | 0.53401 | 0.53514 | 0.55137 | 0.038 |
| RPE1 | 362 | 0.51190 | 0.51311 | 0.52802 | 0.252 |

Both grouped runs lost to Random and Ridge. In particular, the K562
uncertainty ranking was weak. The protected final split remains unscored.

See [the experiment registry](docs/EXPERIMENT_REGISTRY.md) for evidence
paths and [the live guide](docs/LIVE_DEMO_GUIDE.md) for execution.

## Stage 1 reproduction and sources

```powershell
python -B -m pytest -q -p no:cacheprovider tests
python -B scripts/run_phase30.py --line K562 --out outputs/phase30_smoke/run_smoke --smoke
python -B scripts/phase30_jobs.py start --sequential
python -B scripts/phase30_jobs.py status
python -B scripts/report_phase30.py
python -B scripts/verify_phase30.py
```

Evidence: `docs/PHASE30_ERROR_ANALYSIS.md` (why these experiments),
`docs/PHASE30_EXPERIMENTS.md` (what was searched, under what budget and rule),
`docs/PHASE30_ABLATIONS.md` (per-component contribution and cost),
`docs/FINAL_MODEL_REPORT.md` (the decision and its risks),
`docs/MODEL_INTEGRATION_GUIDE.md` (how to serve it),
`docs/EXPERIMENT_REGISTRY.md` (every run a claim depends on).

Arc describes [DES as recovery of the DE set](https://github.com/ArcInstitute/arc-virtual-cell-atlas/blob/main/virtual-cell-challenge/README.md).
The [cell-eval2 metric reference](https://github.com/ArcInstitute/cell-eval2/blob/main/docs/metrics.md)
defines the bulk metrics and overlap calculation. MED-01's quoted rubric does not
specify a distance, evaluator preset or aggregate formula.
