# MED-01 | Stage 1 prediction benchmark

Run `run_20261218T093532Z` · K562 and RPE1 · development panels · cell-eval2 0.22.0

## Decision

- **K562** beat Mean and Ridge on both PDS measures, both overlap proxies and MAE. Adding XGBoost reduced MAE but lowered cosine PDS and the DES proxy.
- **RPE1** beat Mean and Ridge on both PDS measures, both overlap proxies and MAE. Adding XGBoost reduced MAE but lowered cosine PDS and the DES proxy.

## What was tested

The benchmark compares a residual MLP ensemble, kernel ridge regression and XGBoost combined by a weighted mean against the same targets and baselines used in Phase 2.6. Higher PDS and DE overlap are better. Lower MAE is better.

**Scope of the scores.** The installed cell-eval2 package computed both PDS variants and MAE on signed pseudobulk profiles. The package also computed overlap on locally estimated significant gene sets. The source files contain no cell-level distributions or matched Wilcoxon tables, so official Wilcoxon DES and the organizer’s composite remain unverified. The previous field `des_surrogate` measured sign agreement. It appears separately as Sign.

## Results

### K562

926 training targets · 309 validation targets · 309 development targets · 8,563 readouts

MLP / kernel / XGBoost weights were 10% / 80% / 10%. Validation selected `raw`. Verified archived Phase 2.6 prediction and target order.

| Predictor | PDS cosine ↑ | PDS L1 ↑ | DES proxy ↑ | DES off-target ↑ | MAE ↓ | Sign ↑ | Δ Pearson ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Control (zero) | 0.50000 | 0.50000 | 0.00000 | 0.00000 | 0.11297 | 0.00000 | -1.00000 |
| Perturbation-Mean | 0.50000 | 0.50000 | 0.00000 | 0.00000 | 0.11260 | 0.76034 | 0.44848 |
| Ridge-Linear | 0.56672 | 0.53787 | 0.02056 | 0.02179 | 0.11298 | 0.74809 | 0.44770 |
| Phase 2.6 | 0.61962 | 0.56317 | 0.10270 | 0.02728 | 0.10735 | 0.79864 | 0.53796 |
| MLP + kernel + XGBoost | 0.60929 | 0.58159 | 0.11223 | 0.03866 | 0.10864 | 0.79862 | 0.53934 |

The ensemble beats both mandatory baselines on both PDS measures, MAE and both local overlap measures.

Relative to Phase 2.6, the changes were -0.01033 cosine PDS, +0.01842 L1 PDS, +0.00953 DES proxy and +0.00129 MAE.

**DE coverage.** The proxy called an average of 63.9 genes per prediction against 540.6 in the reference. 281 predictions and 293 references contained at least one call. Sign and Δ Pearson used 215 eligible targets.

### RPE1

1077 training targets · 359 validation targets · 359 development targets · 8,747 readouts

MLP / kernel / XGBoost weights were 10% / 80% / 10%. Validation selected `raw`. Verified archived Phase 2.6 prediction and target order.

| Predictor | PDS cosine ↑ | PDS L1 ↑ | DES proxy ↑ | DES off-target ↑ | MAE ↓ | Sign ↑ | Δ Pearson ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Control (zero) | 0.50000 | 0.50000 | 0.00000 | 0.00000 | 0.17295 | 0.00000 | -1.00000 |
| Perturbation-Mean | 0.50000 | 0.50000 | 0.00261 | 0.00292 | 0.16123 | 0.79571 | 0.60747 |
| Ridge-Linear | 0.52741 | 0.53814 | 0.03728 | 0.03773 | 0.16062 | 0.77970 | 0.59163 |
| Phase 2.6 | 0.58172 | 0.59402 | 0.11657 | 0.09472 | 0.15670 | 0.80879 | 0.64157 |
| MLP + kernel + XGBoost | 0.57678 | 0.58455 | 0.09829 | 0.08025 | 0.15515 | 0.80185 | 0.64167 |

The ensemble beats both mandatory baselines on both PDS measures, MAE and both local overlap measures.

Relative to Phase 2.6, the changes were -0.00494 cosine PDS, -0.00946 L1 PDS, -0.01829 DES proxy and -0.00155 MAE.

**DE coverage.** The proxy called an average of 180.2 genes per prediction against 1240.8 in the reference. 324 predictions and 345 references contained at least one call. Sign and Δ Pearson used 288 eligible targets.

## Ablation study

Each leave-one-out comparison removes one family and rescales the remaining weights to sum to one without retuning. The neural model always has three initializations. Single-family rows and equal weighting give additional controls. If validation chose raw predictions, the unadjusted row intentionally equals the full model.

### K562 ablations

| Predictor | PDS cosine ↑ | PDS L1 ↑ | DES proxy ↑ | DES off-target ↑ | MAE ↓ | Sign ↑ | Δ Pearson ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLP + kernel + XGBoost | 0.60929 | 0.58159 | 0.11223 | 0.03866 | 0.10864 | 0.79862 | 0.53934 |
| Without MLP | 0.60791 | 0.58652 | 0.11606 | 0.04249 | 0.10936 | 0.79588 | 0.53517 |
| Without kernel | 0.55689 | 0.52898 | 0.09066 | 0.01023 | 0.10927 | 0.77470 | 0.48221 |
| Without XGBoost | 0.61483 | 0.58739 | 0.11647 | 0.04291 | 0.10912 | 0.79415 | 0.53335 |
| Equal weights | 0.59422 | 0.54792 | 0.09763 | 0.01726 | 0.10766 | 0.80762 | 0.54781 |
| Without correction | 0.60929 | 0.58159 | 0.11223 | 0.03866 | 0.10864 | 0.79862 | 0.53934 |
| Residual MLP ensemble | 0.62550 | 0.53599 | 0.09463 | 0.01589 | 0.10949 | 0.73407 | 0.41312 |
| Kernel ridge | 0.61450 | 0.59446 | 0.12238 | 0.04937 | 0.11014 | 0.79108 | 0.52785 |
| XGBoost | 0.52658 | 0.52105 | 0.08667 | 0.01113 | 0.11065 | 0.77690 | 0.47859 |

The change from adding XGBoost to the matched two-family model was -0.00555 cosine PDS, -0.00580 L1 PDS, -0.00423 DES proxy, -0.00425 off-target DES proxy, -0.00048 MAE.

#### Sensitivity to initialization

The panel and chosen weights stayed fixed. Each repeat changed all three MLP seeds and the XGBoost seed. The Phase 2.6 reference was also refitted with the new MLP seeds.

| Seed | Cosine PDS | L1 PDS | DES proxy | MAE |
|---|---:|---:|---:|---:|
| 7 | 0.60877 | 0.58163 | 0.11550 | 0.10861 |
| 101 | 0.60849 | 0.58134 | 0.11220 | 0.10864 |
| 9137 | 0.60845 | 0.58140 | 0.11240 | 0.10865 |
| Mean ± SD | 0.60857 ± 0.00018 | 0.58146 ± 0.00015 | 0.11336 ± 0.00185 | 0.10864 ± 0.00002 |

#### Paired change and descriptive 95% intervals

Each value is ensemble minus comparator. Intervals resample 2,000 sets of target rows with the original panel ranks held fixed. They do not capture retraining or panel changes.

| Comparator | Cosine PDS | L1 PDS | DES proxy | MAE |
|---|---:|---:|---:|---:|
| Perturbation-Mean | +0.10929 [+0.08956, +0.12793] | +0.08159 [+0.06139, +0.10289] | +0.11223 [+0.08883, +0.13771] | -0.00396 [-0.00607, -0.00198] |
| Ridge-Linear | +0.04257 [+0.02401, +0.06217] | +0.04372 [+0.02968, +0.05893] | +0.09168 [+0.06973, +0.11611] | -0.00434 [-0.00566, -0.00308] |
| Phase 2.6 | -0.01033 [-0.01712, -0.00347] | +0.01842 [+0.01121, +0.02709] | +0.00953 [-0.00076, +0.01742] | +0.00129 [+0.00070, +0.00187] |
| Without XGBoost | -0.00555 [-0.00750, -0.00366] | -0.00580 [-0.00780, -0.00392] | -0.00423 [-0.00572, -0.00277] | -0.00048 [-0.00066, -0.00031] |

### RPE1 ablations

| Predictor | PDS cosine ↑ | PDS L1 ↑ | DES proxy ↑ | DES off-target ↑ | MAE ↓ | Sign ↑ | Δ Pearson ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLP + kernel + XGBoost | 0.57678 | 0.58455 | 0.09829 | 0.08025 | 0.15515 | 0.80185 | 0.64167 |
| Without MLP | 0.57971 | 0.58950 | 0.10605 | 0.08748 | 0.15610 | 0.80090 | 0.63965 |
| Without kernel | 0.52301 | 0.52950 | 0.04371 | 0.02391 | 0.15649 | 0.79815 | 0.61477 |
| Without XGBoost | 0.58275 | 0.59058 | 0.10967 | 0.08881 | 0.15584 | 0.79884 | 0.63830 |
| Equal weights | 0.55096 | 0.55265 | 0.06231 | 0.04157 | 0.15403 | 0.80852 | 0.64406 |
| Without correction | 0.57678 | 0.58455 | 0.09829 | 0.08025 | 0.15515 | 0.80185 | 0.64167 |
| Residual MLP ensemble | 0.53890 | 0.53840 | 0.05992 | 0.03448 | 0.15777 | 0.77939 | 0.57862 |
| Kernel ridge | 0.58409 | 0.59637 | 0.11662 | 0.09509 | 0.15721 | 0.79621 | 0.63528 |
| XGBoost | 0.51547 | 0.52272 | 0.03934 | 0.01985 | 0.15806 | 0.79953 | 0.61558 |

The change from adding XGBoost to the matched two-family model was -0.00597 cosine PDS, -0.00602 L1 PDS, -0.01139 DES proxy, -0.00856 off-target DES proxy, -0.00069 MAE.

#### Sensitivity to initialization

The panel and chosen weights stayed fixed. Each repeat changed all three MLP seeds and the XGBoost seed. The Phase 2.6 reference was also refitted with the new MLP seeds.

| Seed | Cosine PDS | L1 PDS | DES proxy | MAE |
|---|---:|---:|---:|---:|
| 7 | 0.57683 | 0.58446 | 0.10199 | 0.15510 |
| 101 | 0.57649 | 0.58456 | 0.10236 | 0.15505 |
| 9137 | 0.57592 | 0.58462 | 0.09915 | 0.15509 |
| Mean ± SD | 0.57641 ± 0.00046 | 0.58455 ± 0.00008 | 0.10117 ± 0.00175 | 0.15508 ± 0.00002 |

#### Paired change and descriptive 95% intervals

Each value is ensemble minus comparator. Intervals resample 2,000 sets of target rows with the original panel ranks held fixed. They do not capture retraining or panel changes.

| Comparator | Cosine PDS | L1 PDS | DES proxy | MAE |
|---|---:|---:|---:|---:|
| Perturbation-Mean | +0.07678 [+0.06028, +0.09451] | +0.08455 [+0.06591, +0.10467] | +0.09567 [+0.07788, +0.11501] | -0.00608 [-0.00844, -0.00373] |
| Ridge-Linear | +0.04937 [+0.03283, +0.06720] | +0.04641 [+0.03181, +0.06031] | +0.06100 [+0.04571, +0.07853] | -0.00547 [-0.00744, -0.00351] |
| Phase 2.6 | -0.00494 [-0.00925, -0.00170] | -0.00946 [-0.01317, -0.00604] | -0.01829 [-0.02547, -0.01226] | -0.00155 [-0.00198, -0.00110] |
| Without XGBoost | -0.00597 [-0.00913, -0.00325] | -0.00602 [-0.00789, -0.00434] | -0.01139 [-0.01805, -0.00706] | -0.00069 [-0.00090, -0.00047] |

## Evaluation protocol

1. Collapse replicates by target. Use the Phase 2.6 five-way partition with seed 20261218. The supplied X matrices are already signed shifts. Exclude the known invalid RPE1 columns ATF3 and CCL2. Keep the calibration and reserved final partitions out of this comparison.
2. Fit PCA and the input representation from each training fold alone. The MLP predicts 32 PCA coefficients with three initializations. XGBoost uses 80 depth-four multi-output trees on standardized coefficients. Kernel ridge uses observed readout similarities and a symbol prefix prior. All three use a training-only median for the measured self-coordinate.
3. Choose positive mixture weights on three training folds. Prefer candidates beating Mean and Ridge on cosine PDS and MAE. Rank by cosine PDS plus off-target overlap plus fractional MAE improvement over Mean. Use validation only to choose the correction. This local rule is independent of the organizers’ unpublished scoring rule.
4. Freeze weights and checkpoint before scoring development. Use cell-eval2 bulk functions with a zero control origin on the signed shift scale, mid-ranks, denominator N−1 and panel-wide target exclusion for PDS. MAE uses all readouts. Report cosine for historical comparison and L1 for compatibility with the VCC three-metric profile.
5. Estimate significant readouts separately for predicted and observed profiles using two-sided control-based z scores and Benjamini–Hochberg at 5%. Rank by absolute shift. For N real calls, cell-eval2 de_overlap returns the fraction recovered among at most N predicted calls. Rows with either set empty score zero. The off-target column removes the self readout from both lists. The large difference between these columns shows how much the self readout can affect the overlap. Sign and Δ Pearson require at least ten real off-target calls.

The same development panel has been examined in earlier cycles. These comparisons do not establish performance on a fresh blind split. This report covers Stage 1 only.

## Reproduction and sources

Use `configs/phase27.json` and the original H5AD archives. The repository contains per-target metrics, the weight search, seed runs and a verified checkpoint in each dataset folder.

```powershell
python -B scripts/phase27_jobs.py start
python -B scripts/phase27_jobs.py status
python -B scripts/report_phase27.py
```

Arc describes [DES as recovery of the DE set](https://github.com/ArcInstitute/arc-virtual-cell-atlas/blob/main/virtual-cell-challenge/README.md). The [cell-eval2 metric reference](https://github.com/ArcInstitute/cell-eval2/blob/main/docs/metrics.md) defines the bulk metrics and overlap calculation. MED-01’s quoted rubric does not specify a distance, evaluator preset or aggregate formula.
