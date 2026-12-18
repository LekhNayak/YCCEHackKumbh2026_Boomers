# HackKumbh MED-01 notebooks

The eleven notebooks cover data inspection, prediction, uncertainty and retrospective
replay. Notebook 09 runs the policy comparison. Notebook 10 covers the Stage 1 ablations and DES overlap proxy.
The notebooks were validated locally. Kaggle execution remains unverified.

## Order

| # | Notebook | Purpose | Needs |
|---|---|---|---|
| 00 | `00_environment_and_download_v1.ipynb` | GPU/CUDA/RAM detection, dependency versions, dataset download + byte verification + fingerprint | Internet (only if downloading) |
| 01 | `01_dataset_audit_and_eda_v1.ipynb` | Structural audit, the findings that decide the architecture, EDA figures | 00 |
| 02 | `02_preprocessing_and_baselines_v1.ipynb` | Frozen features, target-gene splits, all mandatory Stage 1 baselines | 00 |
| 03 | `03_virtual_cell_predictor_v1.ipynb` | Quick pilot smoke test, then primary GPC-RLR v1 training | 02 |
| 04 | `04_model_evaluation_and_diagnostics_v1.ipynb` | Stage 1 gate checks, collapse diagnostic, per-target analysis, ablations | 03 |
| 05 | `05_uncertainty_estimation_v1.ipynb` | Three-member deep ensemble, per-target epistemic uncertainty, calibration on the `calib` partition | 00 |
| 06 | `06_virtual_oracle_v1.ipynb` | The simulated oracle and a demonstration that its budget and no-leakage rules are enforced in code | 00 |
| 07 | `07_active_learning_benchmark_v1.ipynb` | The 10-round loop under four policies, ALC-AUC against Uniform Random over five seeds | 00 |
| 08 | `08_phase25_replay_v1.ipynb` | Corrected replay and model comparisons for both lines | 00 and repository folders src, scripts, configs |
| 09 | `09_phase26_replay_v1.ipynb` | [Paired acquisition and fidelity benchmark](../docs/PHASE_2_6.md) | 00 and repository folders src, scripts, configs |
| 10 | `10_stage1_heterogeneous_v1.ipynb` | [Stage 1 evaluation and ablations](../docs/STAGE1.md) | 00, repository folders, XGBoost and cell-eval2 |

Notebooks 05–07 are Phase 2. They use the five-way split (`train`/`val`/`calib`/`dev`/`final`)
and never read the reserved `final` partition. Notebook 07 is the long one — 264 model fits,
roughly 30–60 minutes on CPU.

Each notebook re-derives its own state from the seed and does **not** depend on a previous
notebook's in-memory variables, so any one can be run on its own in a fresh session.

## Regenerating them

The notebooks are generated, not hand-edited, so the shared bootstrap and header blocks
cannot drift apart:

```bash
python scripts/make_notebooks.py     # writes all five, then validates with nbformat
```

**Edit `scripts/make_notebooks.py`, not the `.ipynb` files** — a direct edit is overwritten
on the next generation.

## Versioning

Filenames carry `_v1`. Per the project rules a changed experiment becomes a **new file**
(`03_virtual_cell_predictor_v2.ipynb`), never an overwrite. The measured history of every
run lives in `experiments/experiment_registry.csv` and is narrated in
`docs/EXPERIMENT_LOG.md`.

## Setup

Both the data and the `virtualcell` package must be reachable. Every notebook's first cell
locates them and raises an actionable error if it cannot. See `docs/KAGGLE_SETUP.md`
sections 1 and 2.

## Phase 2.5

Notebook 08 invokes the same Python worker as the local benchmark. Attach the
repository with src, configs and scripts under one root. Each run has its own
output directory. For details see [the protocol](../docs/PHASE_2_5.md).

## Command-line equivalent

The notebooks exist because the track requires them; the same pipeline runs headless, which
is what the ablations and the seed sweep use:

```bash
python tests/test_metrics.py                                   # 9 self-checks
python tests/test_phase2.py                                    # 15 self-checks

# Phase 1 (three-way split, preserved exactly as originally reported)
python scripts/run_phase1.py --cell-line K562 --also-audit-other
python scripts/run_phase1.py --cell-line K562 --quick           # smoke test, ~30 s

# Phase 1.5 corrections (five-way split with a reserved 'final' partition)
python scripts/run_phase15.py --cell-line K562
python scripts/run_phase15.py --cell-line RPE1

# Phase 2 uncertainty and active learning
python scripts/run_phase2.py --cell-line K562 --quick           # 3-round smoke test
python scripts/run_phase2.py --cell-line K562
python scripts/compare_uncertainty.py --cell-line K562

# Phase 2.5 and corrected Phase 2 for both datasets
python scripts/phase25_jobs.py start

# Phase 2.6 paired comparison
python scripts/phase26_jobs.py start

# Phase 3.0 cross-fitted stacking, the frozen Stage 1 model
python scripts/run_phase30.py --line K562 --out outputs/phase30_smoke/run_smoke --smoke
python scripts/phase30_jobs.py start --sequential
python scripts/report_phase30.py
python scripts/verify_phase30.py
```
