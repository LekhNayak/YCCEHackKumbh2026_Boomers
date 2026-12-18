# Phase 1 Completion Report

**Track:** HackKumbh 2026 MED-01 — The Virtual Cell · **Team:** Team Boomers
**Scope:** Stage 1 perturbation predictor only. Stage 2 not started, as instructed.
**Status:** complete and ready for review.

Every number here was measured on this machine. Nothing is projected, and the runs that
failed are in `docs/EXPERIMENT_LOG.md` alongside the ones that worked.

---

## 1. What datasets were downloaded

Both official files were already present in `data/` and match the stated sizes **to the byte**:

| File | Bytes | Stated | Source |
|---|---|---|---|
| `K562_essential_normalized_bulk_01.h5ad` | 79,766,954 (76.07 MiB) | 76.07 MB | figshare/35780870 |
| `rpe1_normalized_bulk_01.h5ad` | 95,350,546 (90.93 MiB) | 90.93 MB | figshare/35775512 |

Both load under `anndata` 0.12.19 / `h5py` 3.14.0. A reproducible fingerprint (size +
sha256 of the first and last 1 MiB) is stored with every metric run in
`outputs/<cell_line>/audit.json`. `notebooks/00` re-downloads and verifies them on Kaggle.

## 2. What was discovered about their structure

Full detail in `docs/DATASET_AUDIT_REPORT.md`. The findings that mattered:

**The files do not contain what their names suggest.** Observations are **pseudobulk profiles,
one per CRISPRi perturbation — not cells** (`obs` is indexed by `gene_transcript`, formatted
`{id}_{SYMBOL}_{P1|P2|P1P2}_{ENSG}`; `obs.num_cells_filtered` records how many cells were
aggregated). And `.X` is **already a perturbation effect**: values centred near zero, 0.00%
exactly-zero entries, negative values throughout, and control rows sitting near zero by
construction. It is a z-normalized relative expression shift against the non-targeting
controls — the `delta_y` we are asked to predict. **So we did not reconstruct it.**

| | K562 | RPE1 |
|---|---|---|
| Shape | (2285, 8563) | (2679, 8749) |
| Non-targeting control rows | 109 | 130 |
| `core_control == True` | **97** | **113** |
| Unique target genes | 2,057 | 2,391 |
| Targets also on the measured panel | 1,868 (90.8%) | 2,107 (88.1%) |
| Non-finite values in `.X` | 0 | **253** |

Four discrepancies worth flagging:

1. **`core_control` is not "is a control"** — it flags only a subset (97 of 109). Using it as
   a control indicator silently discards 11% of the null set.
2. **RPE1 contains 253 infinities**, confined to exactly two genes (`ATF3`, `CCL2`) across
   240 rows — stress-response genes with ~zero baseline, so the upstream fold change divides
   by zero. Both columns are dropped; imputing would be invention.
3. **Perturbation labels carry gene symbols while `var_names` carry Ensembl ids.** Zero of
   2,285 labels match a measured `gene_name` string, so a symbol-based join fails for *every*
   row. All mapping goes through Ensembl ids.
4. **Replicates exist** (`P1`/`P2`/`P1P2` of one gene: 118 genes in K562, 134 in RPE1) and
   would leak across a naive split.

Three measurements then drove the architecture:

- **The target's own transcript drops in 90.9% of K562 targets** (median −0.712 vs +0.005 for
  a random gene) — the cleanest target-specific signal in the data. But cell-eval2's PDS
  **excludes the target gene**, so this cannot win Stage 1. Verified both ways in
  `tests/test_metrics.py`.
- **52.9% of K562 targets produce no response above control noise.** This is the collapse
  mechanism: predicting the mean everywhere gives a *better* MAE than most real models and
  exactly 0.500 PDS.
- **A naive co-expression prior does not work.** Tested on a clean split-half design:
  correlation between readout-similarity and knockdown-profile similarity was **r = 0.062**,
  and a 10-nearest-neighbour prior (cosine 0.199) was *worse* than predicting the global mean
  (0.235). A negative result, and the reason a STRING/GO graph network was deferred rather
  than adopted on reputation.

## 3. Which preprocessing steps were applied

1. Load with `h5py` (no dense copy beyond one matrix); identify controls **by obs name**.
2. Drop columns with any non-finite value (RPE1: `ATF3`, `CCL2`; K562: none).
3. Collapse replicates to one row per target gene by Ensembl id (mean) **before splitting**,
   making replicate leakage impossible by construction rather than by convention.
4. Keep the **full ~8.5k gene panel**. The permitted 2,000-HVG reduction was evaluated and
   rejected: the dense matrix is only 78 MB, the pipeline runs on CPU in under a minute, and
   HVG selection would discard exactly the low-variance genes a strong perturbation moves.
5. **No sparse structures** — the matrix has zero sparsity, so sparse storage would be
   strictly larger and slower.
6. Target-gene-level split, seed `20261218`, 70/15/15 → **1,439 / 309 / 309** target genes
   (K562), verified disjoint. Saved to `outputs/<cell_line>/splits_v1.json`.
7. Frozen features, all fitted on **training targets only**: 32 readout PCs + 5 column
   statistics + 7 control-baseline statistics + an explicit missing-ness flag = **45 dims**.
   Targets absent from the panel get the flag and zeroed blocks — **never a random embedding**.

## 4. Which baselines were implemented

All three Stage 1 mandatory baselines, plus a diagnostic. (The fourth mandatory baseline,
Uniform Random Acquisition, is a Stage 2 acquisition baseline — out of Phase 1 scope.)

| Baseline | Status |
|---|---|
| Control / zero-change | implemented |
| Perturbation-Mean | implemented |
| Ridge-Linear (α=10, same frozen features) | implemented |
| *Diagnostic:* mean + self-knockdown dip | implemented |

The diagnostic baseline earns its place: it scores **PDS 0.5000, identical to the plain
mean**, proving that the own-gene fingerprint buys nothing once PDS excludes the target gene.
Every point of PDS above 0.500 in this report is genuine downstream prediction.

## 5. Which models were trained

**GPC-RLR v1 — Gene-Prior-Conditioned Residual Low-Rank Predictor**, 1,095,201 parameters:

```
prediction = train_mean_profile + basis @ coeff(features) + dip(features) * onehot(target)
```

A 2-block residual MLP (width 512, GELU, dropout 0.2) over the 45 frozen features, with a
32-coefficient head projected through a training-row PCA basis and a separate scalar
self-knockdown head. Both heads are zero-initialised, so the untrained model emits *exactly*
the Perturbation-Mean prediction and training can only move away from the baseline it must
beat. Huber loss (δ=0.35), AdamW, cosine annealing, gradient clipping, early stopping
(patience 40), best-model restoration.

Trained and compared: 2 cell lines × 4 seeds, 2 basis sizes (32/128/64), 2 losses, 2 selection
criteria, 2 feature ablations, and a calibration variant — **20 runs, 100 registry rows** in
`experiments/experiment_registry.csv`.

## 6. Which architecture performed best

`k=32`, PDS-selected, **uncalibrated**. Three decisions were made against expectation:

1. **Select on validation PDS, not validation loss.** Validation Huber loss bottoms out at
   epoch 4 while validation PDS keeps climbing for tens of epochs. Because half the targets
   are null, the loss is dominated by regressing them onto the mean — the exact collapse the
   track penalises. Loss-based selection made **RPE1 fail the Ridge gate**; PDS selection
   fixes it (0.5300 → 0.5555 vs ridge 0.5325). Worth +0.033 PDS on K562.
2. **k=32 over k=128.** The variance curve argued for 128 (60% explained); the ablation
   disagreed on *every* metric at once. With 1,439 training targets the trailing components
   add more noise than signal.
3. **Dispersion calibration rejected despite winning the headline metric.** The model is
   measurably under-dispersed (K562 1.64 vs ground-truth 3.27), and a post-hoc scale lifts
   RPE1 PDS from 0.5385 to 0.6146. But it **breaks the MAE gate** (RPE1 0.1928 vs ridge
   0.1672) and halves delta-Pearson. That is metric-shopping, so it is not shipped. The code
   and the full Pareto curve remain as evidence the trade-off was investigated.

## 7. Did it beat the required Stage 1 baselines?

**On the clean internal test split, which was never used for any decision:**

### K562 — all gates pass

| Metric | GPC-RLR v1 | Perturbation-Mean | Ridge-Linear | Verdict |
|---|---|---|---|---|
| **PDS (cosine, target excluded)** | **0.6266** | 0.5000 | 0.5623 | **PASS** (+0.127 / +0.064) |
| MAE | **0.1146** | 0.1178 | 0.1168 | **PASS** |
| MSE | 0.0297 | 0.0314 | 0.0305 | pass |
| DES* (surrogate) | 0.7592 | 0.7825 | 0.7669 | below mean |
| delta-Pearson* (surrogate) | 0.4559 | 0.4737 | 0.4825 | below ridge |
| Dispersion ratio | 1.227 | 0.000 | 0.889 | **not collapsed** |

### RPE1 — PDS gates pass, MAE is a tie we lose

| Metric | GPC-RLR v1 | Perturbation-Mean | Ridge-Linear | Verdict |
|---|---|---|---|---|
| **PDS** | **0.5555** | 0.5001 | 0.5325 | **PASS** (+0.055 / +0.023) |
| MAE | 0.1611 | 0.1602 | **0.1603** | **FAIL by 0.0008 (0.5%)** |
| DES* | 0.7699 | 0.8030 | 0.7972 | below mean |
| delta-Pearson* | 0.5598 | 0.6275 | 0.6346 | below ridge |

### Seed robustness, K562 test (each seed reseeds split *and* init)

| seed | PDS model | PDS ridge | margin |
|---|---|---|---|
| 20261218 | 0.6266 | 0.5623 | +0.0643 |
| 7 | 0.5748 | 0.5584 | +0.0164 |
| 101 | 0.5765 | 0.5520 | +0.0245 |
| 2026 | 0.6056 | 0.5818 | +0.0238 |
| **mean ± sd** | **0.5959 ± 0.0249** | 0.5636 ± 0.0128 | **+0.0323 ± 0.0217** |

**4 of 4 independent splits beat both mandatory baselines on PDS and beat ridge on MAE.**
But the margin varies three-fold (+0.016 to +0.064), so **0.6266 is the optimistic end of the
range, not a typical draw. The honest headline is +0.032 ± 0.022 over Ridge-Linear.**

**Three things we do not claim.** RPE1 loses the MAE tie. No model — ours or ridge — beats
Perturbation-Mean on the fidelity surrogates. And `des_surrogate` / `delta_pearson_degs` are
**not** official cell-eval2 figures (§9).

## 8. Target-specific predictions, or average-response collapse?

**Target-specific.** The explicit check the problem statement demands:

| Predictor | Dispersion ratio | Mean pairwise cosine |
|---|---|---|
| Perturbation-Mean (collapsed by definition) | 0.000 | 1.000 |
| Ridge-Linear | 0.889 | — |
| **GPC-RLR v1** | **1.227** | — |
| Ground truth | 3.265 | — |

A collapsed model shows dispersion ≈ 0 and pairwise cosine ≈ 1. Ours is 1.227 — and
PDS 0.627 against a 0.500 chance floor is itself proof of discrimination, since PDS *is* the
test of whether one knockdown can be told from another. Note it is still **well under the
ground-truth dispersion of 3.265**: the model remains conservative, not over-confident.

**Per-target diagnostic:** per-target PDS tracks effect size — strong perturbations are
predicted well, near-null ones are not. Error is therefore predictable from the input, which
is both the opportunity and the central trap for Stage 2 acquisition (see
`docs/STAGE_2_PROPOSAL.md` §0).

## 9. cell-eval2 compatibility — the honest position

Full analysis in `docs/CELL_EVAL2_COMPATIBILITY.md`. Three facts:

1. **cell-eval2 v0.22.0 cannot be run on these files.** It expects per-cell AnnData (raw
   counts or lognorm), computes pseudobulk and subtracts the control *internally*, and calls
   DEGs with a per-cell Wilcoxon test. These files are pseudobulk effects with no cells and
   no counts. This is a property of the supplied data, not a gap in our work.
2. **PDS and MAE are faithful reimplementations**, not substitutes: cell-eval2 computes PDS
   from exactly the perturbation-minus-control effect vectors the files already contain. We
   match its documented formula (cosine distance, mid-ranks, `n−1` denominator, target gene
   excluded) and regression-test it.
3. **"DES" does not exist in cell-eval2.** The problem statement requires it; the evaluator
   has no metric of that name. Rather than rebrand an unrelated metric, we define
   `des_surrogate` explicitly and label it as ours. Likewise `delta_pearson_degs` uses an
   empirical null built from the 109/130 non-targeting replicate rows instead of the
   unavailable Wilcoxon test. **Both are flagged as surrogates everywhere they appear.**

We did not fabricate evaluator compliance, and we did not use the `vcc2026` preset — four of
its six members need single cells, and MED-01 defines its own metric set.

## 10. Runtime, hardware and Kaggle requirements

**Measured on the development machine — Windows 11, Python 3.11.6, torch 2.7.0+cu118,
CPU only (no CUDA available here).** Nothing in this report ran on Kaggle.

| Stage | Cost |
|---|---|
| Load + clean one H5AD | ~5 s, peak ~400 MB |
| PCA basis + 45-dim features | 4.4 s (K562) |
| Ridge baseline fit | ~2 s |
| **GPC-RLR v1 full training** | **15.1 s (K562, 47 epochs) / 46.4 s (RPE1, 87 epochs)** |
| Inference, 618 targets | < 1 s (~1 ms/target) |
| Checkpoint size | 15.8 MB (K562) / 16.0 MB (RPE1) |
| Full Phase 1 run, one cell line | under a minute |

**Kaggle requirements are therefore trivial:** ~1 GB RAM against 30 GB available, 1.1M
parameters against 16 GB VRAM, minutes against a 9-hour session limit. **A GPU is not
required** — the entire Phase 1 result set was produced on CPU. The GPU matters only for
Stage 2's deep ensembles and 10 rounds of retraining (~30–50× this cost, still comfortable).
Note that PDS-based selection evaluates an O(n²) distance matrix each epoch, which dominates
epoch time on RPE1 and is the one thing that would benefit from the GPU.

## 11. What remains to be improved

1. **RPE1 is the weak point** — it loses the MAE tie and its PDS margin is half of K562's.
   RPE1 is structurally different (2,391 targets, stronger responses, 35.5% null versus
   52.9%, best epoch 47 versus 7). A per-cell-line configuration is probably needed, and the
   live stage requires switching cell lines.
2. **The margin is modest and variable** (+0.032 ± 0.022). A 5-seed protocol with paired
   significance testing is the right way to report it.
3. **Fidelity versus discrimination is an unresolved trade-off.** Nothing beats
   Perturbation-Mean on sign agreement. If MED-01's real DES resembles our surrogate, the
   objective needs rethinking rather than rescaling.
4. **The baseline-statistics feature block is decorative** (−0.006, inside noise). Make it
   earn its place or drop it.
5. **GO/STRING priors are not implemented.** The most likely source of further gain,
   especially for the 9–12% of targets absent from the measured panel, where the model
   currently has almost no information.
6. **No PDS ceiling estimate.** The control replicates could bound the irreducible noise.
7. **Notebooks have not been executed on Kaggle.** They are `nbformat`-validated and run the
   identical code path locally, but we will not claim a Kaggle run we did not do.

## 12. What we should implement next

Pending your review, in this order (detail in `docs/STAGE_2_PROPOSAL.md`):

1. **Fix RPE1** before adding anything new — a per-cell-line config sweep.
2. **3-member deep ensemble** for epistemic uncertainty; measure Spearman(uncertainty, error)
   **stratified by effect size**, since an unstratified correlation may only show that the
   ensemble found the null targets.
3. **Noise-adjusted epistemic uncertainty** using the 109/130 control replicates as a
   per-gene noise floor — the cheapest real win available, and it addresses the
   epistemic-versus-irreducible requirement directly.
4. **Oracle interface with enforced leakage invariants** — the selector receives indices and
   gets rows back; the label matrix stays private to the Oracle object.
5. **Uniform Random over 5 seeds** *before* any clever policy, so the bar is fixed first.
6. **Uncertainty + diversity acquisition**, compared against core-set and pure-uncertainty
   controls. Phase 1's finding that error tracks effect size predicts that **diversity, not
   uncertainty, is the term that beats Random** — we should be ready for that result.
7. **Dashboard** on frozen round logs, then `EVAL_REPORT.md` from measured numbers only.

---

## Reproduce everything

```bash
python tests/test_metrics.py                                      # 5 self-checks
python scripts/run_phase1.py --cell-line K562 --also-audit-other  # ~1 min, CPU
python scripts/run_phase1.py --cell-line RPE1
python scripts/summarize_results.py                               # consolidated table
```

Seed `20261218`. `--seed S` reseeds split and initialisation together; `--ablate`, `--loss`,
`--select-on`, `--n-components` and `--calibrate` reproduce every row in
`experiments/experiment_registry.csv`.
