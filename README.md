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
---

## Repository guide

**Stage 1 is frozen at Phase 3.0**: a cross-fitted stack of a residual MLP and a
tuned kernel ridge (0.25 / 0.75 on both cell lines), with the prediction's deviation
from the observed mean recalibrated. It beats Perturbation-Mean and Ridge-Linear on
both PDS definitions, both DE-overlap proxies and MAE on both datasets, and improves
cosine PDS over Phase 2.6 by +0.048 (K562) and +0.034 (RPE1). It is worse than Phase
2.6 on MAE and on the two local fidelity surrogates; that trade is documented in
[FINAL_MODEL_REPORT.md](docs/FINAL_MODEL_REPORT.md). XGBoost was offered to the
selection and dropped on both lines. See [EVAL_REPORT.md](EVAL_REPORT.md) for both
datasets and the ablation study. The DES column measures overlap on locally
estimated significant sets and is never an official DES score.

**Phase 2.6 compares acquisition policies and fidelity against the Phase 2.5 reference.** The earlier Phase 2 pool overlapped the
checkpoint validation set. Those results are archived. The corrected replay uses
only training targets for acquisition, scores a fixed development panel and keeps
the final partition reserved. The dashboard is deferred.

### Run inference and the live benchmark

The [live demo guide](docs/LIVE_DEMO_GUIDE.md) includes the dataset switch,
a fresh split and a self-refreshing local chart. Use the prepared environment
at the repository root. The chart and result paths must be new.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -B scripts/run_inference.py --line K562
& $py -B scripts/run_simulation.py --line RPE1 --seed 2026 --view outputs/live_demo/profile/demo.html --output outputs/live_demo/profile/demo.json
```

Open the file URL printed at round zero. Stage 1 loads a trusted frozen
checkpoint. Stage 2 fits the Phase 3.0 families from 300 visible labels
and uses Calibrated Hybrid by default. The terminal and chart distinguish live runs
from read-only replay. The live refit never restores the Stage 1 checkpoint.
Calibrated Hybrid beat the five-seed Random average on each of six development
splits per dataset. The next split, seed 777, lost on both datasets. The
[full evaluation](EVAL_REPORT.md) reports both results and the separate
name-group stress test. The protected final partition remains unscored.

### Start here

| Document | What it answers |
|---|---|
| [Final model report](docs/FINAL_MODEL_REPORT.md) | **Start here** for what is frozen for submission, what improved, what failed and the known risks |
| [Stage 1 inference](docs/INFERENCE_ENGINE.md) | Load models, members and baselines |
| [Stage 2 engine](docs/STAGE2_ENGINE.md) | Oracle budgets, evaluation and calibration |
| [Dashboard API](docs/DASHBOARD_API_CONTRACT.md) | Service calls, events and examples |
| [Model integration guide](docs/MODEL_INTEGRATION_GUIDE.md) | The frozen Phase 3.0 checkpoint format |
| [Paired-screen transfer](docs/VCNEXT_PAIRED_SCREEN.md) | The `vcnext` Stage 1 model: the donor screen, the leakage argument, the deviation gain and what it measured |
| [Which model to run](docs/SUBMISSION_MODEL_CHOICE.md) | The rubric block by block, which model wins each, and the two Stage 2 defaults that were set to lose |
| [Prior GNN (GO + STRING)](docs/VCNEXT_PRIOR_GNN.md) | The approved frozen priors as a graph: coverage, the off-panel reach, and the ablation showing the result is GO's and not the graph's |
| [Stage 1 leaderboard](docs/MODEL_LEADERBOARD.md) | Every model on one development panel, which one is best, and how the app picks it without a hard-coded name |
| [Phase 3.0 error analysis](docs/PHASE30_ERROR_ANALYSIS.md) | The out-of-fold diagnosis the cycle was designed from |
| [Phase 3.0 experiments](docs/PHASE30_EXPERIMENTS.md) | What was searched, the budget, the predeclared rule and the leakage policy |
| [Phase 3.0 ablations](docs/PHASE30_ABLATIONS.md) | Per-component contribution, cost and statistical consistency |
| [Experiment registry](docs/EXPERIMENT_REGISTRY.md) | Every run a claim depends on, and how to reproduce it |
| [Stage 1 reproduction](docs/STAGE1.md) | Native bulk scoring, the DES approximation, checkpoint use and ablations |
| [Phase 2.6 comparison](docs/PHASE_2_6.md) | New acquisition rules, fidelity controls, paired results and background commands |
| [Phase 2.5 benchmark](docs/PHASE_2_5.md) | **Start here** for the corrected protocol, model selection and reproducible commands |
| [`docs/PHASE_2_COMPLETION_REPORT.md`](docs/PHASE_2_COMPLETION_REPORT.md) | Historical Phase 2 results from the earlier split |
| [`docs/PHASE_1_5_CORRECTIONS.md`](docs/PHASE_1_5_CORRECTIONS.md) | The six corrections, each verified by measurement |
| [`docs/PHASE_1_COMPLETION_REPORT.md`](docs/PHASE_1_COMPLETION_REPORT.md) | Phase 1: what was built, what it scores, what passes and what does not |
| [`docs/DATASET_AUDIT_REPORT.md`](docs/DATASET_AUDIT_REPORT.md) | What the H5AD files actually contain (it is not what the names suggest) |
| [`docs/RESEARCH_AND_ARCHITECTURE_DECISIONS.md`](docs/RESEARCH_AND_ARCHITECTURE_DECISIONS.md) | The model, the alternatives rejected, and why |
| [`docs/CELL_EVAL2_COMPATIBILITY.md`](docs/CELL_EVAL2_COMPATIBILITY.md) | Native bulk metrics and the limitation on Wilcoxon DE calls |
| [`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md) | Every run, in order, including the ones that failed |
| [`docs/KAGGLE_SETUP.md`](docs/KAGGLE_SETUP.md) | How to run the notebooks on Kaggle |
| [`docs/STAGE_2_PROPOSAL.md`](docs/STAGE_2_PROPOSAL.md) | The original Phase 2 plan, kept so its predictions can be checked against the results |

### Layout

```
src/virtualcell/     data, features, splits, metrics, baselines, model, training,
                     ensemble (uncertainty + blending), oracle, acquisition,
                     phase30/ (families, cross-fitted stacking, tuning, frozen model)
scripts/             run_phase1.py, run_phase15.py, run_phase2.py, compare_uncertainty.py,
                     summarize_results.py, make_notebooks.py (+ notebooks_phase2.py)
notebooks/           twelve Kaggle notebooks, 00 -> 11 (generated by make_notebooks.py)
configs/             dataset_v1.yaml, model_v1.yaml, experiment_v1.yaml
tests/               test_metrics.py (9 checks), test_phase2.py (15 checks), test_phase25.py (7 checks), test_phase26.py (5 checks), test_phase27.py (6 checks), test_phase30.py (7 checks)
outputs/<cell_line>/ Phase 1 results, preserved unchanged
outputs/phase15/     Phase 1.5 corrections, re-measured on the five-way split
outputs/phase2/      archived preliminary runs
outputs/phase25/     versioned runs, model comparisons, replay logs and matched curves
outputs/phase26/     paired fidelity and acquisition comparisons
outputs/phase27/     Stage 1 checkpoints, native metrics and ablation tables
outputs/phase30/     Phase 3.0 diagnostics, tuning records, stacking selection and scores
checkpoints/phase30/ the frozen per-line checkpoints, manifest and reload verification
experiments/         experiment_registry.csv -- one row per Phase 1 run
data/                the two Replogle H5AD files (git-ignored; see configs/dataset_v1.yaml)
```

### Reproduce

```bash
python -m pip install -r requirements-stage1.txt

python scripts/phase30_jobs.py start --sequential   # Phase 3.0, the frozen Stage 1 model
python scripts/phase30_jobs.py status
python scripts/report_phase30.py          # tables, plots and the model manifest
python scripts/verify_phase30.py          # reload every checkpoint and reproduce its predictions

python scripts/phase27_jobs.py start       # both Stage 1 workers
python scripts/phase27_jobs.py status
python scripts/report_phase27.py          # after both workers finish

python -m pytest -q tests
python scripts/phase26_jobs.py start      # Phase 2.6 active-learning benchmark
python scripts/phase26_jobs.py status     # on-demand worker status
python scripts/phase25_jobs.py start      # Phase 2.5 reference benchmark
python scripts/phase25_jobs.py status     # read latest saved state on demand

python tests/test_metrics.py        # 9 checks: PDS conventions, BH-FDR, split hygiene
python tests/test_phase2.py         # 15 checks: oracle guarantees, policies, ALC-AUC

python scripts/run_phase1.py  --cell-line K562 --also-audit-other   # ~1 min
python scripts/run_phase15.py --cell-line K562                      # ~2 min
python scripts/run_phase2.py  --cell-line K562 --quick              # ~3 min smoke test
python scripts/run_phase2.py  --cell-line K562                      # ~30 min (264 fits)
python scripts/summarize_results.py                                 # consolidated table
```

`split_seed` and `model_seed` are separate: the first decides partition membership, the
second decides initialisation. Both default to `20261218`. Phase 1 runs on CPU in about a
minute per cell line; the Phase 2 loop takes roughly half an hour. A GPU is detected and
used automatically when present, and helps most in the Phase 2 loop.

The five-way split reserves a **`final`** partition that is read only when
`run_phase15.py --score-final` is passed. Phase 2 never touches it.

## Stage 2 ensemble comparison

See the [paired ensemble comparison](docs/ENSEMBLE_SWEEP.md) for the six MLP and kernel ridge configurations, the historical and fresh split seeds, and how to read the results.

## Dashboard

A web dashboard (React + FastAPI adapter) is in `frontend/` and `backend/`. See [docs/DASHBOARD_APP.md](docs/DASHBOARD_APP.md) to run it.
