# Dataset Audit Report — Replogle et al. (2022) Normalized Pseudobulk

Every figure below was measured from the files themselves (`scripts/run_phase1.py`,
`notebooks/01_dataset_audit_and_eda_v1.ipynb`). Nothing is inferred from a variable name.

## 1. Files

| | K562 | RPE1 |
|---|---|---|
| Filename | `K562_essential_normalized_bulk_01.h5ad` | `rpe1_normalized_bulk_01.h5ad` |
| Source | <https://ndownloader.figshare.com/files/35780870> | <https://ndownloader.figshare.com/files/35775512> |
| Size on disk | 79,766,954 B (76.07 MiB) | 95,350,546 B (90.93 MiB) |
| Stated size | 76.07 MB | 90.93 MB |
| Match | exact | exact |
| Loads via h5py / anndata 0.12.19 | yes | yes |

Both files match the problem statement's stated sizes to the byte. A reproducible
fingerprint (size + sha256 of the first and last 1 MiB) is recorded with every metric run in
`outputs/<cell_line>/audit.json`.

## 2. AnnData structure

```
root keys : ['X', 'obs', 'var']        # no layers, no raw, no uns, no obsm/varm
X         : dense float32, (n_obs x n_genes)
obs index : 'gene_transcript'
var index : 'gene_id'   (Ensembl)
```

| | K562 | RPE1 |
|---|---|---|
| `adata.shape` | (2285, 8563) | (2679, 8749) |
| `.X` dtype | float32, **dense** | float32, **dense** |
| Sparse? | No — and *zero* values are absent entirely | No |
| `.layers`, `.raw`, `.uns` | all empty / absent | all empty / absent |
| `obs` columns | 16 | 16 |
| `var` columns | 9 | 9 |
| Duplicate obs names | 0 | 0 |
| Duplicate gene ids | 0 | 0 |
| Duplicate gene symbols | 2 | 1 |

`obs` columns: `UMI_count_unfiltered`, `num_cells_unfiltered`, `num_cells_filtered`,
`control_expr`, `fold_expr`, `pct_expr`, `core_control`, `mean_leverage_score`,
`std_leverage_score`, `energy_test_p_value`, `anderson_darling_counts`,
`mann_whitney_counts`, `z_gemgroup_UMI`, `mitopercent`, `TE_ratio`, `cnv_score_z`.

`var` columns: `gene_name` (categorical), `mean`, `std`, `cv`, `in_matrix`, `gini`,
`clean_mean`, `clean_std`, `clean_cv`.

## 3. What an observation is, and what `.X` means

**Observations are pseudobulk profiles, one per CRISPRi perturbation — not cells.**

Evidence:
- `obs` is indexed by `gene_transcript`, formatted
  `{library_id}_{SYMBOL}_{P1|P2|P1P2}_{ENSG}`, e.g. `10135_ZMAT2_P2_ENSG00000146007`. That
  is a guide/target identifier, not a cell barcode.
- `obs.num_cells_filtered` (median 116 in K562, 71 in RPE1) states how many cells were
  aggregated into each row.
- 2,285 rows against a screen of ~1,900 essential genes is the right order for
  perturbations, not for the ~360,000 cells in the underlying experiment.

**`.X` is already a perturbation effect (delta), not expression.**

Evidence:
- Values are centred near zero and symmetric about it (K562 first 400 rows: mean +0.005,
  sd 0.147, range −3.06 to +19.61). Raw counts cannot be negative; log-normalized
  expression is not centred on zero.
- **Exactly zero values do not occur** (0.0000% of entries). An expression matrix of 8.5k
  genes would be dominated by zeros; a continuous normalized shift has none.
- The 109 non-targeting control rows have a mean |value| of 0.081 versus 0.117 for
  perturbation rows — controls sit near zero *by construction*, which is what a
  relative-to-control quantity does.
- `var` carries `mean`/`std`/`clean_mean`/`clean_std` separately, i.e. the absolute
  expression statistics were factored out of the matrix.

This matches the Replogle release's documented "normalized bulk" product: a z-normalized
relative expression shift against the non-targeting control population.

> **Machine-learning consequence.** The supervised target `delta_y` is *already in the
> file*. Reconstructing or re-normalizing it would double-normalize. Within one cell line
> there is exactly one control state and it is already subtracted, so the control enters the
> model as per-gene *baseline descriptors* (`var/mean`, `cv`, `gini`, `clean_*`), not as a
> per-sample input vector. `configs/dataset_v1.yaml` sets `recompute_delta: false`.
>
> **Evaluator consequence.** cell-eval2 wants per-cell counts and runs its own
> pseudobulk-and-subtract plus a per-cell Wilcoxon test. Neither is possible here. Fully
> documented in `docs/CELL_EVAL2_COMPATIBILITY.md`.

## 4. Expression statistics

| | K562 | RPE1 |
|---|---|---|
| Mean (first 400 rows) | +0.0054 | affected by `inf`, see §6 |
| Std | 0.1467 | — |
| Min / Max | −3.06 / +19.61 | −3.99 / `inf` |
| Exactly-zero fraction | 0.0000% | 0.0000% |
| NaN count | 0 | 0 |
| **Infinite count** | 0 | **253** |
| Per-gene mean over all rows, abs max | 0.292 | — |

The heavy right tail (max +19.6 against a 0.147 standard deviation) is the reason the model
uses **Huber loss**: squared error on this matrix is dominated by a handful of extreme
gene/perturbation pairs.

Missing values in `obs` metadata (not in `.X`): K562 has 109 NaN in `control_expr` and 151
in `fold_expr`/`pct_expr`; RPE1 has 135 and 191. These align with the control rows, for
which a fold change against control is undefined. We do not use those columns as features.

## 5. Biological structure

| | K562 | RPE1 |
|---|---|---|
| Total rows | 2,285 | 2,679 |
| Non-targeting control rows (by name) | **109** | **130** |
| `core_control == True` | **97** | **113** |
| Perturbation rows | 2,176 | 2,549 |
| **Unique target genes (Ensembl)** | **2,057** | **2,391** |
| Measured genes (after cleaning) | 8,563 | 8,747 |
| Targets also on the measured panel | 1,868 (90.8%) | 2,107 (88.1%) |
| Median self-knockdown effect | **−0.712** | **−0.640** |

**Replicate structure** (rows per target gene):

| Rows | K562 targets | RPE1 targets |
|---|---|---|
| 1 | 1,939 | 2,257 |
| 2 | 117 | 114 |
| 3 | 1 | 18 |
| 5 | 0 | 2 |

These are the `P1`, `P2` and `P1P2` protospacer variants of the same gene. They are
collapsed by Ensembl id (mean) **before** splitting, so a sibling replicate cannot leak
across the train/validation boundary.

### Discrepancy: `core_control` is not "is a control"

**`core_control` flags only a subset of the non-targeting rows** — 97 of 109 in K562, 113 of
130 in RPE1. Using it as a control indicator silently discards 12 and 17 control replicates
respectively. We identify controls from the obs name (`non-targeting`) and use **all** of
them, which matters because those rows are our empirical null for the DEG surrogate
(`docs/CELL_EVAL2_COMPATIBILITY.md` §4).

### Perturbation labels are valid gene identifiers

Every perturbation row carries a well-formed Ensembl id in its final name field, and
90.8% / 88.1% of targets appear in the measured `var` panel. **No perturbation label equals
a measured `gene_name` string** (0 of 2,285) — the labels carry symbols while `var_names`
carry Ensembl ids, so any mapping *must* go through the Ensembl id. Matching on symbols
would silently fail for every row.

## 6. Data-quality defect in RPE1

**253 infinite values, confined to exactly 2 genes — `ATF3` and `CCL2` — spread across 240
perturbation rows.**

Both are immediate-early stress/inflammatory response genes with near-zero baseline
expression in RPE1, so the fold-change computation in the upstream normalization divides by
approximately zero.

**Handling:** both columns are dropped (8,749 → 8,747 genes). Imputing a fold change for a
gene whose control baseline is ~0 would be invention, and clipping to a finite sentinel
would inject an artefact into 240 of 2,549 rows. This is recorded in
`outputs/RPE1/audit.json` as `dropped_genes: ["ATF3", "CCL2"]`. K562 needs no cleaning.

## 7. Cross-cell-line overlap

| Quantity | Count |
|---|---|
| K562 measured genes | 8,563 |
| RPE1 measured genes | 8,747 |
| **Shared measured genes** | **7,226** (84.4% of K562, 82.6% of RPE1) |
| K562 target genes | 2,057 |
| RPE1 target genes | 2,391 |
| **Shared target genes** | **2,055** (99.9% of K562) |

Near-total target overlap but only ~84% gene-panel overlap. The live-stage requirement to
*switch from K562 to RPE1* is therefore a feature-space change, not a target-space one: the
pipeline must refit its gene basis and gene-indexed features per cell line, which it does
(`features.build_features` is called per dataset and the basis is cached per cell line).

## 8. The two findings that drive the architecture

### (a) The self-knockdown dip is the cleanest target-specific signal — and PDS ignores it

| | K562 | RPE1 |
|---|---|---|
| Median effect on the target's own transcript | **−0.712** | **−0.640** |
| Median effect on a random transcript | +0.005 | −0.014 |
| Fraction of targets with own-gene effect < −0.3 | **90.9%** | — |
| Fraction with own-gene effect < −1.0 | 28.4% | — |

CRISPRi works, and it shows. But cell-eval2's `pds_*` metrics **exclude the target gene by
default**. We verified the consequence directly
(`tests/test_metrics.py::test_pds_excludes_target_gene`): a predictor consisting of nothing
but the dip scores >0.9 PDS *without* exclusion and *at chance* with it. The measured
`mean_plus_self_knockdown` baseline scores PDS 0.5001 — identical to the plain mean. So the
dip earns a cheap dedicated head (it matters for MAE and for biologist-facing display) but
cannot carry Stage 1.

### (b) Over half of all perturbations do nothing measurable

| | K562 | RPE1 |
|---|---|---|
| Perturbed row L2 norm, median | 12.57 | 21.20 |
| Non-targeting row L2 norm, median | 9.05 | 9.78 |
| **Fraction of targets at or below the control 95th percentile** | **52.9%** | **35.5%** |

This is the mechanism behind the problem statement's warning. Because most targets are
near-null, predicting the perturbation mean everywhere earns a *better* MAE than most real
models (measured: 0.1139 for the mean versus 0.1191 for ridge) while scoring exactly chance
on PDS.

**Direct consequence for model selection.** We found experimentally that validation Huber
loss bottoms out around epoch 4 while validation PDS keeps improving for tens of epochs
after. Selecting on loss stops training just past the Perturbation-Mean baseline. All
reported models therefore select on validation PDS. Full diagnosis in
`docs/EXPERIMENT_LOG.md`.

### (c) The response is only moderately low-rank

Cumulative variance explained by the top principal components of the centred
perturbation × gene matrix:

| PCs | K562 | RPE1 |
|---|---|---|
| 1 | 0.107 | 0.169 |
| 16 | 0.406 | 0.524 |
| 32 | 0.468 | 0.586 |
| 64 | 0.532 | 0.641 |
| **128** | **0.602** | **0.697** |
| 256 | 0.685 | 0.762 |
| 512 | 0.787 | 0.839 |

Low enough that a 128-dimensional output basis is a ~1,100x output-parameter saving over a
dense 8,563-way head; high enough that 16 or 32 dimensions discards real biology.

### (d) A naive co-expression prior does not work — measured, not assumed

We tested the attractive hypothesis that genes co-varying as *readouts* have similar
*knockdown profiles*, on a clean split-half design (prior built from one half of the
perturbations, similarity evaluated on the other):

- Pearson(column-prior similarity, knockdown-profile similarity) = **0.062** over 484,620 pairs.
- Cosine to the true profile: 1-NN prior **0.100**, 10-NN prior mean **0.199**, global mean
  **0.235**.

**A nearest-neighbour prior is worse than predicting the mean.** This is a genuine negative
result and it is why the model *learns* which prior directions matter rather than applying a
fixed kernel or graph-neighbour average — and why a STRING/GO graph neural network was
deferred rather than adopted on reputation.

## 9. Recommendations for feature preprocessing

1. **Do not recompute the delta.** It is the file's content.
2. **Map identifiers through Ensembl ids, never symbols.** Perturbation labels carry symbols
   and `var_names` carry Ensembl ids; a symbol join fails for every row.
3. **Identify controls by obs name, not `core_control`,** or lose 11% of the null set.
4. **Collapse replicates before splitting**, keyed on Ensembl id.
5. **Drop RPE1's `ATF3` and `CCL2`.** Do not impute.
6. **Keep the full ~8.5k gene panel.** The 2,000-HVG reduction is permitted but unnecessary:
   the dense matrix is 78 MB and the full pipeline runs on CPU in under a minute. Selecting
   HVGs would also have to be refitted per cell line and would discard low-variance genes
   that are precisely the ones a strong perturbation moves.
7. **Do not use sparse structures.** The matrix has zero sparsity; sparse storage would be
   strictly larger and slower.
8. **Handle unmeasured targets explicitly** (9.2% of K562, 11.9% of RPE1) with a
   missing-ness flag and zeroed feature blocks, never a random embedding.
9. **Use Huber, not MSE,** given the +19.6 tail.
10. **Select models on PDS, not on loss.** See §8(b).

## 10. Figures

`outputs/figures/eda_K562_v1.png`, produced by
`notebooks/01_dataset_audit_and_eda_v1.ipynb`: the delta distribution, the perturbed-versus-
control effect-magnitude overlay with the control p95 line, the self-knockdown fingerprint,
the cumulative variance curve with the chosen basis marked, per-gene mean |delta|, and the
replicate histogram.
