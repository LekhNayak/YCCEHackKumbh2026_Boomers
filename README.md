# PS ID: MED-01

# The Virtual Cell: Flight Simulator for Living Cells

## Team Name
**Team Boomers**

## Team Members
1. Lekh Nayak
2. Chiranjan Sahu
3. Vedant Tamboli

---

## Problem Statement

### The Virtual Cell: Flight Simulator for Living Cells

**Category:** Software – Computational Biology & Active Experimental Design

**Relevant Domain:** Drug Discovery, Functional Genomics & Single-Cell Systems Biology

**Target Users:** Computational biologists, translational R&D scientists, and target-discovery teams.

### Problem Definition

Predict how a human cell's transcriptome shifts after an unseen CRISPRi knockdown, then decide which genes to test next under a fixed wet-lab budget.

Naive models collapse to the average perturbed cell, which scores acceptable MSE while failing to tell one knockdown from another, and classic active-learning heuristics routinely lose to random gene selection.

### Inputs

- Unperturbed control cells plus frozen gene priors (GO, STRING, Harmonizome, NCBI Gene embeddings, or precomputed ESM2).
- Tune/dev datasets:
  - `K562_essential_normalized_bulk_01.h5ad`
  - `rpe1_normalized_bulk_01.h5ad`
- A hidden ground-truth `.h5ad` split, revealed in 10 batches during the active-learning loop (20 genes per round, 200 total).

### Required Outputs

- **Stage 1:** Predicted pseudobulk expression shift (delta-y) for each unseen CRISPRi target gene.
- **Stage 2:** A 10-round acquisition policy that picks 20 genes per round and updates the model after each revealed batch.
- Calibrated per-gene epistemic uncertainty driving acquisition.
- Biologist triage dashboard showing the 10-round error curve against Random/Linear baselines and explaining why each batch was selected.
- `EVAL_REPORT.md` with PDS, DES, delta_pearson_degs (FDR ≤ 0.05), MAE, ALC-AUC, and Spearman rho against the mandatory baselines.

### Expected Outcome

Stage 1 must strictly beat Perturbation-Mean on PDS and beat Ridge-Linear on cell-eval2.

Stage 2 must achieve an ALC-AUC better than Uniform Random Acquisition across rounds 1 to 10, while predicted uncertainty tracks actual out-of-distribution error.