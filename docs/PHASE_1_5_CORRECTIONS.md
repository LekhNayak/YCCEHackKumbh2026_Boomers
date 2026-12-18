# Phase 1.5 — Corrections Report

Six corrections, each verified by measurement. Phase 1 artefacts under `outputs/K562/`,
`outputs/RPE1/` and `experiments/experiment_registry.csv` are untouched; everything here
lands in `outputs/phase15/<cell_line>/`.

Reproduce: `python scripts/run_phase15.py --cell-line K562` (and `--cell-line RPE1`).

---

## Item 1 — RPE1 target grouping — **CONFIRMED BUG, FIXED**

**The bug was real and the expected count was exactly right.** RPE1 carries an Ensembl id
that is the literal string `"nan"`, shared by **three distinct gene symbols**:

| Symbol | Why its id is missing |
|---|---|
| `RBM14-RBM4` | read-through transcript |
| `NEDD8-MDP1` | read-through transcript |
| `PRSS50` | no Ensembl id in the source release |

Grouping replicates purely on the Ensembl id therefore **merged three biologically distinct
perturbations into a single averaged row**. That is a genuine data-integrity defect, not a
cosmetic one: it averaged unrelated knockdown profiles together and under-counted the
target set.

**Fix** (`data.grouping_key`): the collapsing key is the Ensembl id when valid, else
`SYMBOL:<symbol>`. A new `PerturbationData.target_key` field carries a guaranteed-unique
identifier, and `make_target_splits` now *rejects* duplicate keys outright so this class of
bug cannot recur silently.

| Cell line | Targets before | Targets after | Symbol-keyed |
|---|---|---|---|
| K562 | 2,057 | **2,057** (unchanged) | 0 |
| RPE1 | 2,391 | **2,393** ✓ | 3 |

K562 has zero affected rows, so **all Phase 1 K562 results remain valid as reported**.
Phase 1 RPE1 figures are superseded, because the fix changes its target set.

`target_col` now also falls back to a symbol lookup, so a target whose id is missing can
still be located on the measured panel.

---

## Item 2 — PDS exclusion convention — **ADOPTED; PHASE 1 FIGURES UNAFFECTED**

Panel-wide exclusion is now the default (`exclusion="panel"`): the union of all target
columns is dropped **once**, so every pairwise distance is computed over an identical gene
set.

The reason to prefer it is an asymmetry argument, not an empirical one. Under per-row
masking, `d(pred_i, true_j)` compares a vector blanked at gene `g_i` against one blanked at
`g_j` — different coordinates — while the diagonal `d(pred_i, true_i)` is the only pair
blanked at a *shared* coordinate. In principle that can only favour the diagonal.

**Measured, the effect is negligible** (dev split):

| Predictor | panel | per_row | none | panel − per_row |
|---|---|---|---|---|
| **K562** perturbation_mean | 0.5000 | 0.5000 | 0.5000 | 0.0000 |
| **K562** ridge_linear | 0.5636 | 0.5640 | 0.5644 | −0.0004 |
| **K562** gpc_pds | 0.6073 | 0.6069 | 0.6343 | **+0.0004** |
| **RPE1** ridge_linear | 0.5258 | 0.5257 | 0.5256 | +0.0001 |
| **RPE1** gpc_pds | 0.5513 | 0.5508 | 0.5606 | **+0.0005** |

Panel-wide is marginally *higher*, not lower, because only ~3.3% of genes are involved.
**So the Phase 1 numbers were not inflated and stand as reported.** Dropping the exclusion
entirely does matter (+0.027 on K562), which is why some exclusion is essential.

Regression tests added: `test_pds_exclusion_conventions` (each mode scores the right number
of genes; an unknown mode raises) and `test_panel_exclusion_blocks_the_own_gene_trick` (a
dip-only predictor scores >0.9 with no exclusion and <0.75 under panel-wide).

---

## Item 3 — `split_seed` separated from `model_seed` — **DONE**

Phase 1's single `--seed` drove partition membership *and* weight initialisation, so its
"seed sweep" varied both at once and could not attribute the spread to either. They are now
independent arguments throughout (`--split-seed`, `--model-seed`). This is what makes the
Phase 2 deep ensemble meaningful: members share partitions exactly and differ only in
initialisation, so their disagreement is epistemic rather than a split artefact.

---

## Item 4 — Weighted blend of the PDS- and loss-selected predictors — **EVALUATED**

Weights chosen on **validation only**, then applied unchanged to calib, dev and final.

### K562 validation grid

| w(PDS-selected) | val PDS | val MAE |
|---|---|---|
| **1.00** | **0.6072** ← chosen | 0.1152 |
| 0.75 | 0.6018 | 0.1147 |
| 0.50 | 0.5907 | 0.1145 |
| 0.25 | 0.5777 | 0.1145 |
| 0.00 | 0.5711 | 0.1147 |

### RPE1 validation grid

| w(PDS-selected) | val PDS | val MAE |
|---|---|---|
| **1.00** | **0.5559** ← chosen | 0.1610 |
| 0.75 | 0.5338 | 0.1576 |
| 0.50 | 0.5259 | 0.1555 |
| 0.25 | 0.5195 | 0.1546 |
| 0.00 | 0.5108 | 0.1551 |

**Validation picks pure PDS-selection (w=1.00) on both cell lines.** PDS rises
monotonically with the weight while MAE is nearly flat, so there is no interior optimum on
the headline metric.

### The honest complication

On the **dev** split, K562's `blend_0.50` almost matches pure PDS-selection on
discrimination while recovering most of the fidelity:

| K562 dev | PDS | MAE | DES* | dPearson* |
|---|---|---|---|---|
| gpc_loss | 0.5842 | 0.1103 | 0.7533 | 0.4452 |
| **blend_0.50** | 0.6062 | **0.1105** | **0.7483** | **0.4315** |
| blend_0.75 | **0.6100** | 0.1110 | 0.7395 | 0.4108 |
| gpc_pds (w=1.00) | 0.6073 | 0.1116 | 0.7263 | 0.3823 |

And on RPE1, `blend_0.50` is the only configuration that passes **all four** dev gates,
because `gpc_pds` fails the MAE comparison:

| RPE1 dev | PDS | ridge PDS | MAE | ridge MAE | all gates? |
|---|---|---|---|---|---|
| gpc_pds | 0.5513 | 0.5258 | 0.1657 | 0.1613 | **no** (MAE) |
| blend_0.75 | 0.5403 | 0.5258 | 0.1616 | 0.1613 | **no** (MAE, by 0.0003) |
| blend_0.50 | 0.5290 | 0.5258 | **0.1588** | 0.1613 | **yes** |

**We do not claim blend_0.50 fixes RPE1.** On *validation* its PDS (0.5259) is marginally
**below** ridge (0.5264), so it fails there and passes on dev — a sign flip across splits
means the margin is noise, not signal. The defensible statement is that **on RPE1 no blend
weight reliably clears all four gates**: w=1.00 wins PDS and loses MAE, w=0.50 wins MAE and
ties ridge on PDS. This is a real Pareto trade-off with no dominating configuration.

---

## Item 5 — Reserved final evaluation split — **DONE**

`splits.py` now produces five partitions. `final` is read only when
`run_phase15.py --score-final` is passed explicitly, and never by Phase 2.

| Partition | Share | K562 | RPE1 | Used for |
|---|---|---|---|---|
| train | 45% | 926 | 1,077 | model fitting |
| val | 15% | 309 | 359 | selection, early stopping, blend weight |
| calib | 10% | 206 | 239 | uncertainty calibration (Phase 2) |
| dev | 15% | 309 | 359 | development comparisons (the Phase 1 "test") |
| **final** | 15% | 309 | 359 | **RESERVED — scored once** |

All previous comparisons are retained as development results and are labelled as such.
`check_no_leakage` verifies every pair is disjoint and that the partitions exactly cover
the target set.

Note the consequence: training now sees 926 K562 targets instead of Phase 1's 1,439, so
Phase 1.5 numbers are **not** directly comparable with Phase 1's — less training data, as
the price of a reserved split and a calibration partition.

---

## Item 6 — Identical splits, features and conventions — **DONE**

`run_phase15.py` builds exactly one feature space (from `train` only) and one significance
mask per partition, then hands the same objects to every baseline and every model. All
report through the same `metrics.evaluate` with the same `exclusion="panel"` convention.
Nothing is fitted per-predictor except each predictor's own parameters.

---

## Phase 1.5 results — dev split, panel-wide exclusion

### K562 (309 held-out target genes)

| predictor | PDS | MAE | DES* | dPearson* | disp |
|---|---|---|---|---|---|
| control_zero | 0.5000 | 0.1130 | 0.0000 | −1.0000 | 0.000 |
| perturbation_mean | 0.5000 | 0.1126 | 0.7603 | 0.4485 | 0.000 |
| mean_plus_self_knockdown | 0.5000 | 0.1126 | 0.7603 | 0.4485 | 0.150 |
| ridge_linear | 0.5636 | 0.1141 | 0.7445 | 0.4394 | 1.081 |
| gpc_loss | 0.5842 | **0.1103** | 0.7533 | 0.4452 | 0.918 |
| **gpc_pds** | **0.6073** | 0.1116 | 0.7263 | 0.3823 | 1.300 |

All four Stage 1 gates **PASS**.

### RPE1 (359 held-out target genes)

| predictor | PDS | MAE | DES* | dPearson* | disp |
|---|---|---|---|---|---|
| perturbation_mean | 0.5000 | 0.1612 | 0.7957 | 0.6075 | 0.000 |
| ridge_linear | 0.5258 | 0.1613 | 0.7786 | 0.5837 | 0.547 |
| gpc_loss | 0.5077 | **0.1568** | 0.7872 | 0.5804 | 0.407 |
| **gpc_pds** | **0.5513** | 0.1657 | 0.7360 | 0.4926 | 0.940 |

PDS gates **PASS**; the MAE-versus-ridge gate **FAILS** (0.1657 vs 0.1613), as in Phase 1.

\* `DES*` and `dPearson*` use a surrogate DEG null — see `docs/CELL_EVAL2_COMPATIBILITY.md`.
They are not official cell-eval2 figures.

---

## What these corrections did and did not change

**Changed:** RPE1's target set (2,391 → 2,393) and therefore all RPE1 figures; the training
set size, because `calib` and `final` were carved out; the ability to attribute variance to
split versus initialisation.

**Did not change:** the K562 conclusion. The ranking
`gpc_pds > gpc_loss > ridge_linear > perturbation_mean = control_zero` on PDS holds under
every exclusion convention, on both the old and new splits.

**Still unresolved:** RPE1's MAE gate. It is not a bug, a convention artefact or a blend-weight
choice — it is a genuine property of the model on that cell line, and it survived all six
corrections.
