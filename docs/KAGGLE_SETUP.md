# Kaggle Setup and Execution Guide

**Honesty note:** the notebooks in `notebooks/` have **not** been executed on Kaggle. They
were authored and validated locally (`nbformat` validation plus a full local run of the
identical code path in `scripts/run_phase1.py`). The Phase 1 metrics in
`docs/PHASE_1_COMPLETION_REPORT.md` come from that local CPU run, not from a Kaggle session.
Run them on Kaggle to reproduce under GPU.

## 1. One-time: get the data onto Kaggle

Two routes. **Route B is strongly recommended** — Kaggle Internet access is a per-notebook
toggle that also disables submission in some competition contexts, and re-downloading
170 MB on every session is wasted time.

### Route A — download inside the notebook (needs Internet enabled)

1. Open <https://www.kaggle.com> and sign in.
2. **Create > New Notebook.**
3. Open the right-hand **Notebook settings** panel.
4. Set **Accelerator** to **GPU T4 x2** (or P100 — the code detects whichever it gets).
5. Toggle **Internet** to **On**.
6. Upload and run `notebooks/00_environment_and_download_v1.ipynb`. It fetches both files
   into `/kaggle/working/data/` and verifies their byte sizes.

### Route B — attach as a Kaggle Dataset (recommended)

1. Download both files locally once:
   - `K562_essential_normalized_bulk_01.h5ad` — <https://ndownloader.figshare.com/files/35780870> (79,766,954 bytes)
   - `rpe1_normalized_bulk_01.h5ad` — <https://ndownloader.figshare.com/files/35775512> (95,350,546 bytes)
2. **Create > New Dataset**, upload both `.h5ad` files, title it e.g. `replogle-2022-bulk`.
3. In your notebook, **Add Input > Datasets >** your dataset.
4. It lands at `/kaggle/input/replogle-2022-bulk/`. No Internet needed, nothing re-downloads.

The notebooks locate the files automatically: they scan `./data`, `/kaggle/working/data`,
and every directory under `/kaggle/input/`, and raise a clear, actionable error if neither
file is found.

## 2. One-time: get the code onto Kaggle

The real logic lives in `src/virtualcell/`, not duplicated across five notebooks. Pick one:

- **As a second Kaggle Dataset (recommended):** zip the repo's `src/`, `scripts/`,
  `configs/` and `tests/` folders, upload as a dataset named e.g. `virtualcell-src`, and
  **Add Input** it. The notebooks' bootstrap cell finds it on `sys.path` automatically.
- **As notebook file uploads:** Kaggle's file browser accepts a folder upload into
  `/kaggle/working/`.
- **From GitHub** (needs Internet): `!git clone <repo-url> /kaggle/working/repo`.

Every notebook's first code cell runs this bootstrap and tells you precisely what to do if
it cannot find the package.

## 3. Execution order

| # | Notebook | Does | Runtime (GPU) |
|---|---|---|---|
| 00 | `00_environment_and_download_v1.ipynb` | Detect GPU/CUDA/RAM, record dependency versions, fetch and verify both H5ADs | ~2 min |
| 01 | `01_dataset_audit_and_eda_v1.ipynb` | Full structural audit, EDA plots, writes `DATASET_AUDIT_REPORT` figures | ~3 min |
| 02 | `02_preprocessing_and_baselines_v1.ipynb` | Features, splits, all four baselines + metrics | ~3 min |
| 03 | `03_virtual_cell_predictor_v1.ipynb` | Quick pilot smoke test, then primary GPC-RLR v1 training | ~5–15 min |
| 04 | `04_model_evaluation_and_diagnostics_v1.ipynb` | Stage 1 gates, per-target diagnostics, collapse check, ablations | ~5 min |

After each successful notebook: **Save Version > Save & Run All (Commit)**. That snapshots
`/kaggle/working/` so checkpoints and metrics survive the session.

## 4. Exporting results

Everything the pipeline writes goes under `/kaggle/working/` (notebook 03 sets
`OUT_DIR = /kaggle/working/outputs/<cell_line>`):

```
/kaggle/working/outputs/K562/
├── audit.json
├── splits_v1.json
├── feature_space_v1.npz
├── baselines_v1/{metrics.json,predictions_val.npz}
└── model_v1/{gpc_rlr_v1.pt,metrics.json,training_history.json,predictions_*.npz}
```

Download from the notebook's **Output** tab, or in a committed version from the **Data**
tab. Copy them back into the repo's `outputs/` to keep the registry consistent.

## 5. Kaggle constraints this pipeline respects

| Constraint | How |
|---|---|
| Detect, don't assume, the GPU | `train.detect_device()` reports the real device name and VRAM |
| CPU fallback | Fully supported — the entire Phase 1 run was *done* on CPU |
| Session time limit (9h / 12h) | Full training is minutes, not hours |
| RAM (~30 GB) | Peak well under 1 GB; one dense 78 MB matrix |
| GPU memory (16 GB) | ~1.2M parameters; batches of 128 x 141 features |
| No repeated downloads | Route B, plus byte-size verification before any re-fetch |
| Sparse where suitable | Deliberately **not** used: the delta matrix has zero sparsity, so sparse storage would be strictly larger. Documented in the architecture notes. |
| Cache preprocessed data | `feature_space_v1.npz` holds the basis, mean profile and standardisation so experiments re-run without recomputing the SVD |
| No personal API credentials | Nothing in this repo reads `kaggle.json` or any token |

## 6. Known gotchas

- **`torch.use_deterministic_algorithms(True, warn_only=True)`** is set for
  reproducibility. On some Kaggle CUDA builds a scatter op warns; that is expected and
  harmless (hence `warn_only`).
- **Mixed precision is off by default.** The low-rank head multiplies by a PCA basis whose
  trailing components have small magnitude; fp16 there costs accuracy for no meaningful
  speed-up on a model this size. Leave `amp: false` unless you have measured otherwise.
- **`pip install cell-eval2`** is *not* required for Phase 1 and the notebooks do not do it.
  See `docs/CELL_EVAL2_COMPATIBILITY.md` for why the evaluator cannot consume these files.
