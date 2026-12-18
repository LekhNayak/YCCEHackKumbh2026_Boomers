# Notebooks — HackKumbh 2026 MED-01, Phase 1

Five Kaggle-ready notebooks covering Stage 1: dataset audit through to a trained, evaluated
perturbation predictor.

**These notebooks have not been executed on Kaggle.** They were authored and validated
locally: every notebook passes `nbformat.validate`, and the identical code path was run
end-to-end on CPU via `scripts/run_phase1.py`, which is where the metrics in
`docs/PHASE_1_COMPLETION_REPORT.md` come from. Run them on Kaggle to reproduce under GPU.

## Order

| # | Notebook | Purpose | Needs |
|---|---|---|---|
| 00 | `00_environment_and_download_v1.ipynb` | GPU/CUDA/RAM detection, dependency versions, dataset download + byte verification + fingerprint | Internet (only if downloading) |
| 01 | `01_dataset_audit_and_eda_v1.ipynb` | Structural audit, the findings that decide the architecture, EDA figures | 00 |
| 02 | `02_preprocessing_and_baselines_v1.ipynb` | Frozen features, target-gene splits, all mandatory Stage 1 baselines | 00 |
| 03 | `03_virtual_cell_predictor_v1.ipynb` | Quick pilot smoke test, then primary GPC-RLR v1 training | 02 |
| 04 | `04_model_evaluation_and_diagnostics_v1.ipynb` | Stage 1 gate checks, collapse diagnostic, per-target analysis, ablations | 03 |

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

## Command-line equivalent

The notebooks exist because the track requires them; the same pipeline runs headless, which
is what the ablations and the seed sweep use:

```bash
python tests/test_metrics.py                                   # 5 self-checks
python scripts/run_phase1.py --cell-line K562 --also-audit-other
python scripts/run_phase1.py --cell-line RPE1
python scripts/run_phase1.py --cell-line K562 --quick           # smoke test, ~30 s
```
