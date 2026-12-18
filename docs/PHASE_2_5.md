# Phase 2.5 — model comparison and corrected benchmark

Use the two existing normalized Replogle H5AD files in `data/`. No network calls or external annotations are needed. The rows already encode pseudobulk shifts. Replicates stay together by target. RPE1 uses the fixed panel from the original audit, excluding ATF3 and CCL2. Unexpected nonfinite values stop the run.

## What changed

The earlier Phase 2 pool included validation targets whose outcomes could affect checkpoint selection before the oracle released them. The original curves also used the calibration panel for scoring. Preserve `outputs/phase2/` as history. Its scores cannot establish a win under the corrected protocol.

| Role | Use in the new run |
|---|---|
| Train | Split into 300 known examples and a hidden pool. Each query releases 20 rows, ten times. |
| Validation | Separate supervised comparisons after the active runs finish. |
| Calibration | Check predicted errors using the initial fitted estimator. No selection or fitting here. |
| Development | Fixed panel for learning curves, matched baselines and descriptive error analysis. |
| Final | Reserved. Its responses never enter training, selection or scoring. |

The H5AD reader loads the archive and checks file integrity. The predictor gets only a compact matrix of observed rows. Each policy starts with the same 300 labels for a given start seed, draws from train only and appends the oracle's returned rows. Each model rebuilds its features from this visible subset. The full-train supervised comparison runs last, isolated from the acquisition loop. A regression test replaces every hidden response with a large constant and checks that the first predictions, estimated errors and all six selection rules stay unchanged.

## Model and uncertainty choices

- The feature builder clips observed response columns and masks each training target's own entry in its readout features. Its PCA basis uses only currently observed rows. Model inputs omit dataset-wide expression statistics.
- Compare a compact three-member residual network with a robust coefficient loss and a cosine penalty, a nonlinear kernel ridge model and several fixed blends. The kernel combines response similarity and a gene-symbol spelling heuristic. Prefix overlap can flatter generalization. Check the grouped holdout, response-only comparison and name-overlap slices before interpreting gains.
- Use three-fold validation **inside the initial 300** to choose the predictor and epoch budget. Maximize mean fold PDS among candidates whose mean MAE is at most the better of Mean and Ridge. If all fail, record the failure and use the lowest-MAE challenger. Freeze the choice for all policies within that start.
- Fit a regularized error predictor on out-of-fold residuals from those initial examples. Compare raw neural disagreement, relative disagreement, a control-noise adjustment, distance, model disagreement and predicted error. The calibrated output estimates absolute error, which includes measurement noise. Neural disagreement is a proxy for epistemic uncertainty even when a kernel wins. Check Spearman correlations and calibration bins before claiming useful uncertainty.
- The separate supervised run compares PCA dimensions 16/32/64/128, feature statistics, loss terms, symbol ablations, kernel regularization and Extra Trees. Compatible Phase 1.5 predictions are re-scored only after checking the data fingerprint, partitions, truth and column mapping. The new Ridge uses the current features. The archived Ridge remains a separate reference.

## Reproduce locally

From the repository root in a Python environment with numpy, scipy, scikit-learn, h5py and torch, run the following commands as needed. Install psutil for the memory-aware parallel launcher and pytest for the tests.

```powershell
python -B -m pytest -p no:cacheprovider -q tests
python -B scripts/phase25_jobs.py start
python -B scripts/phase25_jobs.py status
python -B scripts/phase25_jobs.py resume --run RUN_ID
```

The launcher stays attached to its host process, writes logs quietly and staggers the two single-threaded CPU workers. It queues the second worker if available RAM is low. Keep the host running. Status reads the job heartbeat, worker state and last reported round on demand. A stale heartbeat means the process needs verification. There are no scheduled messages.

Each launch creates a new directory below `outputs/phase25/`. Resuming a stopped run checks the code, configuration and data manifest, reconstructs the visible labels from saved batches and continues from the last fully saved round. The model choice is recomputed deterministically. A fresh run is required when inputs change. For a shorter software check use a separate directory.

```powershell
python -B scripts/run_phase25.py --line K562 --smoke --out outputs/phase25_smoke/local
```

## Read the results

Each cell line has its own manifest, partition indices and per-start directories. Each start includes the selection table, grouped test, calibration report, initial metrics, policy curves, oracle audits and compact PyTorch checkpoints. Checkpoints reconstruct the basis from the same archive and row order. The worker verifies a prediction and uncertainty round trip at the start of every replay.

- `start_*/summary.json` compares each policy with the mean and sample SD of five random runs. Mean and Ridge are re-fitted on the identical acquired examples. Every curve includes round zero for context. Normalized trapezoidal ALC-AUC includes rounds 1 through 10 only. Higher PDS and lower MAE are better.
- `summary.json` averages the within-start policy margins over two starting subsets. They share a fixed development panel. Their spread is descriptive and does not establish statistical significance.
- `supervised.json` records validation comparisons, development metrics, error slices and changes against the archived models. `supervised_dev.npz` stores predictions and uncertainty features for the development panel.
- PDS and MAE are local calculations. DES and delta Pearson on selected genes are explicitly local surrogates. This workflow has no official hidden evaluation scores. Treat all development results as provisional.

The standalone `run_phase2.py` and notebooks 05–07 preserve the original GPC comparison with the corrected pool and development panel. They can use the distinct validation set for checkpoint selection. Phase 2.5 goes further by restricting replay selection to the initial examples. Notebook 08 launches the Phase 2.5 worker directly.

