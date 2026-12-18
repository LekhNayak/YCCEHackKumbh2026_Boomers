# Research and Architecture Decisions — Stage 1 Predictor

Phase 1 deliverable. Every claim about the data here is measured, not assumed; the
measurements live in `docs/DATASET_AUDIT_REPORT.md`.

## 1. What the data forced us to conclude before choosing a model

Four measurements changed the architecture. They are worth stating first because the
usual answer to this problem — "a target-conditioned MLP over highly variable genes" —
is the wrong shape for at least two of them.

**(a) The supplied matrix is already the prediction target.**
`.X` holds a z-normalized relative expression shift against non-targeting controls, one
row per perturbation. There is no absolute expression, no counts, no single cells. So
`f(target_features, control_state, cell_context) -> delta_y` collapses to
`f(target_features) -> delta_y` within a cell line: there is exactly one control state and
it is already subtracted out. Reconstructing a delta would double-normalize. The control
state still enters, but as *per-gene baseline descriptors* (`var/mean`, `var/cv`,
`var/gini`, `clean_*`), not as a per-sample input vector.

**(b) The target's own transcript dip is the most reliable signal, and PDS deliberately
ignores it.** The target's own gene drops in 90.9% of K562 targets (median -0.71, versus
~0.00 for a random gene). But cell-eval2's `pds_*` metrics **exclude the target gene by
default**. We confirmed experimentally that a predictor consisting of nothing but that dip
scores >0.9 PDS without exclusion and *at chance* with it. So the dip is worth modelling
(it is what a biologist checks first, and it matters for MAE and for the dashboard) but it
cannot carry Stage 1. It gets its own cheap scalar head and is kept out of the main
objective's way.

**(c) Roughly half of all perturbations do essentially nothing.** 52.9% of K562
perturbation rows have an L2 norm at or below the 95th percentile of the *control* rows.
This is the mechanism behind the problem statement's warning about collapse: because most
targets are near-null, predicting the perturbation mean everywhere earns a respectable MSE
and a near-perfect-looking MAE while scoring 0.50 PDS. Any model selected on MSE alone
will walk straight into this trap. We select on PDS and treat MAE as a guardrail.

**(d) The response is only moderately low-rank.** Top 128 PCs explain 60.2% of variance in
K562 (16 PCs: 40.6%; 512 PCs: 78.7%). Low enough that a 128-dim output basis is a large
and well-justified parameter saving; high enough that collapsing to 16 or 32 dimensions
throws away real biology. We chose k=128 and ablated k=32 to check.

**(e) A naive co-expression kernel does not work.** We tested the obvious strong prior —
genes that co-vary as readouts should have similar knockdown profiles — on a clean
split-half design. Correlation between column-prior similarity and knockdown-profile
similarity was **r = 0.062**, and a 10-nearest-neighbour prior prediction scored *worse*
cosine to the truth (0.199) than simply predicting the global mean (0.235). This is a
genuine negative result and it is why the model learns which prior directions matter
rather than using a fixed kernel or a graph-neighbour average.

## 2. Selected architecture: GPC-RLR v1

**Gene-Prior-Conditioned Residual Low-Rank Predictor.**

```
prediction = mean_profile  +  basis @ coeff(features)  +  dip(features) * onehot(target)
             └ train mean ┘   └──── low-rank module response ────┘   └ self-knockdown ┘
```

| Component | Choice | Reason |
|---|---|---|
| Target encoder | 128 readout PCs + 5 column stats + 7 baseline stats + missing flag (141 dims) | Every feature is computable for a gene never perturbed in training |
| Trunk | 2 pre-norm residual blocks, width 512, GELU, dropout 0.2 | Small enough to not overfit 1,439 training targets |
| Output head | 128 coefficients projected through a frozen train-row PCA basis | ~1,100x fewer output parameters than a dense 8,563-way head, and regularizes toward the subspace the biology occupies |
| Self-knockdown head | 1 scalar, written into the target's own column | Models (b) explicitly instead of making an 8,563-way layer rediscover it |
| Residual base | Training perturbation mean, with zero-initialised heads | The network *starts* exactly at the Perturbation-Mean baseline and can only improve on it |
| Loss | Huber, delta=0.35 | MSE is dominated by a few extreme genes (max +19.6); verified by ablation |

Total: **~1.1M parameters** at k=32, **~1.2M** at k=128 — trivially Kaggle-sized.

### Why the residual-plus-zero-init formulation matters

Initialising both output heads to zero means the untrained model emits the
Perturbation-Mean prediction exactly. Training can therefore only move away from the
mandatory baseline we must beat, and the early-stopping curve is read directly as
"how much better than Perturbation-Mean did we get". It also removes the usual failure
mode where a freshly initialised multi-output head emits noise and the optimiser spends
its first epochs crawling back to the mean.

### Leakage control in the features

The readout PCs are the target gene's loadings on a PCA basis of the **training rows
only**. That uses the gene's *column* across training perturbations — never its own row —
so it remains available and leakage-free for a held-out target. The PCA basis, the feature
standardisation, the mean profile and the ridge alpha are all fitted on training targets
only. Replicates (P1/P2/P1P2 of one gene) are collapsed to one row *before* splitting, so
a sibling replicate cannot straddle the split.

## 3. Alternatives considered

| Family | Verdict | Reason |
|---|---|---|
| **Multi-output Ridge** | Kept as mandatory baseline | Strong, instant, and genuinely competitive — it reached 0.553 PDS in the pilot. Linear in the prior features, so it cannot express the interaction between a gene's module position and its expression level. |
| **Target-conditioned MLP, dense output** | Rejected | 512 x 8,563 = 4.4M output parameters against 1,439 training targets. Overfits and discards the known low-rank structure for nothing. |
| **Residual MLP (chosen trunk)** | Adopted | Cheap, stable, and the residual-on-mean framing is what makes the baseline comparison legible. |
| **Gene-embedding-conditioned nets (GEARS-style)** | Deferred | The core idea — condition on a learned gene embedding — is what we do; GEARS additionally needs a GO/STRING graph and single-cell data for its autoencoder. Not justified before the graph priors show measurable value. |
| **Graph neural network over STRING/GO** | Deferred, not dismissed | Our (e) result says a *fixed* graph-neighbour average loses to the mean, so a GNN's message passing over that same graph starts from a weak signal. Worth revisiting with learned edge weights once GO/STRING identifier mapping is cached; PyTorch Geometric is already approved. |
| **Gradient boosting (LightGBM/XGBoost)** | Rejected | 8,563 independent regressors per cell line. Hours of fit time for a model that cannot share structure across output genes, which is precisely the structure that helps here. |
| **scGPT / State / Evo fine-tuning** | Out of scope by the rules, and wrong shape | They consume single cells; we have pseudobulk deltas. Explicitly excluded by the problem statement. |

## 4. Why this should generalise to unseen target genes

1. **No identity features.** The model has no learned per-gene embedding table and no
   one-hot over the training target set, so there is no parameter that an unseen gene
   lacks. The only target-specific index used is the column of its own transcript, and a
   missing one is handled by an explicit flag with zeroed blocks — not a random vector.
2. **Features describe the gene as a readout, not as a perturbation.** A held-out target's
   PC loadings come from its behaviour as a *measured gene* across training perturbations,
   information that exists for any gene on the panel.
3. **The output basis is shared.** Predictions are constrained to a 128-dim subspace
   estimated from 1,439 training responses, so an unseen target cannot produce an
   arbitrary 8,563-dim vector; it must express itself in directions the biology actually
   uses.
4. **The split tests exactly this.** 309 validation and 309 test target genes, disjoint
   from training at the gene level, with replicates collapsed beforehand.

The honest limitation: 189 of 2,057 K562 targets (9.2%) are not themselves on the measured
panel. For those, the readout block is unavailable and the model degrades toward the mean
profile. We report that rather than papering over it.

## 5. Computational cost (measured, not estimated)

| Stage | Cost on the development machine (CPU, no GPU) |
|---|---|
| Load + clean one H5AD | ~5 s, peak ~400 MB |
| PCA basis + feature build (k=128) | ~35 s (one `np.linalg.svd` on 1,439 x 8,563) |
| Ridge baseline fit | ~2 s |
| GPC-RLR full training, CPU | see `experiments/experiment_registry.csv` |
| Inference, 618 targets | sub-second |

Dense matrices here are small: 2,285 x 8,563 float32 is 78 MB. Sparse operations buy
nothing — the delta matrix has **no zeros at all** (it is a continuous shift), so sparse
storage would be strictly worse. Kaggle's 16 GB GPU and 30 GB RAM are far beyond what this
needs; the entire pipeline runs on CPU, so a GPU shortage never blocks the hackathon.

This leaves ample headroom for Stage 2, where a deep ensemble of 3–5 members and 10 rounds
of retraining multiply the training cost by roughly 30–50x.

## 6. Risks and what we would change next

- **PDS ceiling unknown.** We have not computed `compute_ceiling`-style replicate
  agreement, so we do not know how much of the remaining PDS gap is irreducible
  measurement noise. The 109 control replicates could support such an estimate.
- **The null-response majority.** A two-stage design — first classify "will this target do
  anything at all", then predict the profile for those that will — is the most promising
  next architectural step, and it maps directly onto the Stage 2 acquisition problem.
- **GO/STRING priors are not yet in.** They are the most likely source of further gain for
  the 9.2% of targets with no readout features, and for unseen genes in the hidden split.
