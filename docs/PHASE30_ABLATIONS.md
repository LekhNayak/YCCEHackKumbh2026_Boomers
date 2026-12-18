# Phase 3.0 | Ablation study

Written for: the MED-01 modelling team and reviewers checking that each claimed
gain is attributable.

Run `run_20261218T103835Z`. Each row changes **one** component of the selected
model and holds everything else fixed. Rows marked *(train OOF)* are measured on
training folds and are part of the selection record; rows marked *(dev)* are
measured once on the frozen development panel and are reporting only. Metric
provenance is unchanged from Stage 1: cosine PDS, L1 PDS, MAE and both overlap
columns come from cell-eval2 0.22.0 bulk functions; the overlap inputs are locally
estimated significant-gene sets, not Wilcoxon DE; Sign and Δ Pearson are local
surrogates.

Selected model, both lines: **0.25 × residual MLP + 0.75 × kernel ridge**, tuned
per line, with correction `gain_1.10` (K562) and `raw` (RPE1).

---

## 1. Contribution of each component

Every cell is **the selected model minus the variant**. For PDS and overlap a
positive number means the component earns its place. **For MAE the sign is
inverted by the metric's direction**: a positive Δ MAE means the selected model has
the *higher*, i.e. worse, error. Costs are measured on one thread.

### K562

| Component removed or replaced | Variant | Δ PDS cosine | Δ PDS L1 | Δ DE overlap | Δ MAE | Cost |
|---|---|---:|---:|---:|---:|---|
| Deviation gain 1.10 → 1.00 | `gain_1.00` *(dev)* | +0.0091 | +0.0067 | +0.0050 | +0.0017 | free |
| Kernel member | `only_mlp` *(dev)* | +0.0246 | +0.0574 | +0.0367 | +0.0001 | 0.4 s fit |
| MLP member | `only_kernel` *(dev)* | +0.0138 | −0.0060 | −0.0064 | −0.0025 | 1.3 s fit |
| Cross-fitted weights → Phase 2.7 fixed | `phase30_phase27_weights` *(dev)* | +0.0127 | −0.0007 | −0.0044 | −0.0002 | free |
| Cross-fitted weights → equal | `phase30_equal` *(dev)* | −0.0107 | +0.0196 | +0.0125 | +0.0025 | free |
| Kernel tuning | Phase 2.7 constants *(train OOF)* | +0.0306 | — | +0.0290 | +0.0039 | 43 s search |
| Magnitude loss term | Phase 2.7 objective *(train OOF)* | +0.0219 | — | +0.0188 | +0.0029 | 37 s search |
| Dropping XGBoost | Phase 2.7 fixed mixture *(train OOF)* | +0.0061 | — | −0.0021 | −0.0002 | saves 2.0 s |

### RPE1

| Component removed or replaced | Variant | Δ PDS cosine | Δ PDS L1 | Δ DE overlap | Δ MAE | Cost |
|---|---|---:|---:|---:|---:|---|
| Deviation gain (selected `raw`, so none applied) | — | 0.0000 | 0.0000 | 0.0000 | 0.0000 | free |
| Kernel member | `only_mlp` *(dev)* | +0.0093 | +0.0546 | +0.0419 | −0.0055 | 0.5 s fit |
| MLP member | `only_kernel` *(dev)* | −0.0007 | −0.0096 | −0.0145 | −0.0060 | 1.6 s fit |
| Cross-fitted weights → Phase 2.7 fixed | `phase30_phase27_weights` *(dev)* | +0.0083 | +0.0006 | +0.0008 | +0.0001 | free |
| Cross-fitted weights → equal | `phase30_equal` *(dev)* | +0.0014 | +0.0114 | +0.0160 | +0.0022 | free |
| Kernel tuning | Phase 2.7 constants *(train OOF)* | +0.0254 | — | +0.0391 | +0.0064 | 55 s search |
| Magnitude loss term | Phase 2.7 objective *(train OOF)* | +0.0476 | — | +0.0290 | +0.0065 | 47 s search |
| Dropping XGBoost | Phase 2.7 fixed mixture *(train OOF)* | +0.0065 | — | −0.0033 | −0.0003 | saves 2.4 s |

**Statistical consistency.** The only component repeated across seeds is the
selected model itself: three independent initialisations give cosine PDS
0.67056 / 0.66919 / 0.66614 on K562 (SD 0.0022) and 0.61679 / 0.61800 / 0.61723 on
RPE1 (SD 0.0006). Treat a |Δ| below about 0.005 as inside the initialisation
spread — that covers the two cells marked ±0.001 and the RPE1 `only_kernel` row.
The kernel and neural tuning rows are deterministic given the fold split, and the
per-ablation seed repeats were not run; that is a budget decision, not a result.

**How to read the negative cells.** On RPE1 the kernel alone equals the selected
mixture on cosine PDS and is ahead on L1 PDS and overlap; the MLP's 0.25 weight is
bought with MAE (0.0060 lower) and nothing else, which is exactly what the
declared rule optimises. On K562 equal weighting beats the selection on L1 PDS and
overlap while giving up 0.011 of cosine PDS. Both are trade-offs inside the
declared rule, not oversights — and both say the kernel is the model and the rest
is trim.

## 2. Ensemble size

| Members | K562 PDS cosine *(train OOF)* | RPE1 PDS cosine *(train OOF)* |
|---|---:|---:|
| 1 (kernel) | 0.62790 | 0.60823 |
| **2 (kernel + MLP, selected)** | **0.62796** | 0.60753 |
| 3 (+ XGBoost, Phase 2.7 shape) | 0.62185 | 0.60105 |
| 5 (equal, all families) | 0.58544 | 0.55376 |

Returns are flat at two members and negative beyond. A fourth or fifth family makes
the ensemble strictly worse on both lines. This is the direct answer to "does
adding another model improve the ensemble": **no, and we can now say why** — §2 of
`PHASE30_ERROR_ANALYSIS.md` shows the additional families have residuals correlated
0.93–0.99 with members already present.

## 3. Representation and dimensionality reduction

| Variant | K562 | RPE1 | Verdict |
|---|---|---|---|
| Latent dimension 32 → 64 *(train OOF neural PDS)* | 0.59704 → 0.61090 | 0.53529 → 0.54003 | helps K562 slightly, flat on RPE1; not selected because the magnitude objective dominates both |
| Basis rank 32 vs 128, oracle reconstruction MAE | 0.09405 vs 0.09120 | 0.12503 vs 0.12080 | 0.003 of MAE; not the bottleneck |
| Kernel response similarity only *(train OOF)* | 0.54352 | 0.52038 | the response features alone are the weaker half |
| Kernel symbol prior only *(train OOF)* | 0.57750 | **0.57840** | on RPE1 the name heuristic alone matches the full kernel |
| Kernel, both groups | 0.59007 | 0.57787 | shipped |
| Reduced-rank ridge as a member | weight 0.0 | weight 0.0 | generalises, adds no diversity |
| PLS as a member | weight 0.0 | weight 0.0 | residual correlation 0.994 with reduced-rank ridge |

The feature representation itself was left unchanged, and §4 of the error analysis
is the evidence for that decision rather than an omission.

## 4. Loss function

Out-of-fold neural cosine PDS, three folds, everything else fixed:

| Objective | K562 | RPE1 |
|---|---:|---:|
| Plain MAE | 0.58686 | 0.53126 |
| Huber β 0.5 | *(baseline includes 0.15 cosine)* | — |
| Huber + 0.15 cosine (Phase 2.7) | 0.59704 | 0.53529 |
| Huber + 0.40 cosine | 0.61075 | 0.55381 |
| **Huber + 0.15 cosine + 0.10 magnitude (selected)** | **0.61898** | **0.58289** |

Directional and magnitude terms each help; the pure error losses are the worst. No
single term was optimised at the expense of the rest — the selected point also has
the best off-target overlap of the eight (0.0285 and 0.0579) and the worst MAE
(0.1168 and 0.1665), which is the trade the gate then bounds.

## 5. Regularisation and residual connections

| Variant *(train OOF neural PDS)* | K562 | RPE1 |
|---|---:|---:|
| Width 128, dropout 0.2 (selected) | 0.61898 | 0.58289 |
| Width 256, dropout 0.3, 24 epochs, cosine schedule | 0.59925 | 0.54044 |
| 30 epochs + cosine schedule | 0.59367 | 0.53725 |
| 5 members instead of 3 | 0.59620 | 0.53341 |
| Kernel ridge `alpha` 0.5 → tuned (1.04 / 3.07) | part of the +0.031 / +0.025 kernel gain | |

The residual connection itself was not ablated: it is load-bearing in the Phase 1.5
design (`docs/INFERENCE_HANDOFF.md` §3.2, both heads zero-initialised so an
untrained model emits exactly Perturbation-Mean), and removing it would change the
zero-initialisation property that the leakage tests rely on. Stated as a gap, not a
result.

## 6. Uncertainty calibration

| Variant | K562 ρ(error) dev | RPE1 ρ(error) dev |
|---|---:|---:|
| No calibration, family disagreement only | 0.332 | 0.194 |
| No calibration, bootstrap kernel only | 0.291 | 0.241 |
| Deep-ensemble spread only (Phase 2.5 style) | 0.188 | 0.207 |
| **Calibrated non-negative combination (selected)** | **0.357** | **0.280** |

Calibration is worth +0.025 to +0.039 of Spearman over the best single signal, and
the calibrator is fitted on the `calib` partition, which no other Stage 1 component
reads. Cost: one extra prediction pass over 206 / 239 rows, ~2 s.

## 7. The deviation gain, as a curve

Reported on development, never selected on it. Full rows are in
`outputs/phase30/run_20261218T103835Z/<line>/ablation.csv` and plotted in
`gain_tradeoff.png`.

| Gain | K562 PDS cosine | K562 MAE | K562 dispersion | RPE1 PDS cosine | RPE1 MAE | RPE1 dispersion |
|---|---:|---:|---:|---:|---:|---:|
| 0.70 | 0.61965 | 0.10781 | 1.20 | — | — | — |
| 1.00 | 0.65842 | 0.11082 | 1.82 | 0.61584 | 0.15967 | 1.01 |
| **selected** | **0.66749** | **0.11248** | **2.05** | **0.61584** | **0.15967** | **1.01** |
| 1.40 | 0.69391 | 0.11896 | 2.79 | 0.64759 | 0.17363 | 1.43 |
| 1.70 | 0.71575 | 0.12717 | 3.64 | 0.66284 | 0.18758 | 1.74 |
| 2.20 | 0.73530 | 0.14347 | 5.34 | 0.67891 | 0.21524 | 2.27 |
| _Ground truth_ | 1.00000 | 0.00000 | **3.69** | 1.00000 | 0.00000 | **1.84** |

The last row is the point of the table. The gain that would match the truth's own
dispersion is about 1.70 on both lines, and at that setting cosine PDS is 0.716 and
0.663. We ship 1.10 and 1.00 because the declared MAE gate — beat Perturbation-Mean
and Ridge-Linear — binds long before dispersion is calibrated. **The selected model
is still under-dispersed by roughly 1.8× on both lines.** That is a known, measured,
deliberately accepted limitation, and it is the first thing to revisit if the
organisers' composite weighs discrimination above absolute error.
