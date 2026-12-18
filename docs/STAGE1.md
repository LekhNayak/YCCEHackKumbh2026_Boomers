# Stage 1 | MLP, kernel ridge and XGBoost

The Stage 1 report lives in [EVAL_REPORT.md](../EVAL_REPORT.md). This experiment
compares supervised predictions on the same development targets as Phase 2.6.
Its unit of analysis is a held-out target. The earlier active-learning AUCs are
a separate evaluation of a 300-to-500-label budget.

## Run locally

Use Python 3.11. The following commands reproduce the two CPU jobs from the
repository root on Windows. The notebook equivalent is
[notebook 10](../notebooks/10_stage1_heterogeneous_v1.ipynb).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-stage1.txt
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests
.\.venv\Scripts\python.exe -B scripts/phase27_jobs.py start
.\.venv\Scripts\python.exe -B scripts/phase27_jobs.py status
.\.venv\Scripts\python.exe -B scripts/report_phase27.py
```

The launcher staggers worker startup to avoid simultaneous loading peaks.
Keep the supervisor alive. It checks memory before starting a second worker.
Both processes log to files below `outputs/phase27/<run>/`. The status command
reads the latest heartbeat and worker states on demand. Run the report command
once both have finished. It creates EVAL_REPORT.md and stage1_scores.csv inside
that run. The root report records the original completed comparison.

To run a single cell line, pass `--line K562` or `--line RPE1` and a fresh
`--out` directory to `scripts/run_phase27.py`. Each line has an independent
fitted checkpoint. The worker checks its code and input manifest if restarted
in an existing directory and re-executes its fits from scratch.

## What was locked

- Fit all input statistics, PCA bases and model parameters within training rows.
  Use the supplied controls for local DE null estimates. The pre-existing RPE1
  panel excludes the two invalid columns identified by the original data audit.
- Estimate positive weights on three training folds. A residual MLP ensemble
  and XGBoost predict 32 PCA coefficients. Kernel ridge works in the full response
  space using observed response features and a symbol spelling prior. Similar
  names can overstate generalization to unrelated targets.
- Select an optional correction on validation only. Save the model before seeing
  development outcomes. The two fitted mixtures selected raw predictions.
- Re-score Phase 2.6 on identical rows. When its prediction archive is present,
  check the fingerprint, partitions, identifiers and regenerated predictions.
  Otherwise reconstruct the frozen supervised Phase 2.6 recipe with the original
  seeds and model definitions. Keep the calibration and final partitions reserved.
- Remove each family in turn and renormalize the remaining mixture. Hold the
  selected correction fixed. Also compare the single families, equal weighting,
  no correction, zero, Mean and Ridge. Three paired seed refits change model
  randomness while keeping the dataset and hyperparameters fixed.

## Read the evidence

| Artifact | Contents |
|---|---|
| `manifest.json`, `partitions.json` | Software versions, configuration, dataset fingerprint and split indices |
| `oof.json`, `locked.json` | All training-fold candidates, weights, validation and correction |
| `scores.json`, `ablation.csv` | Full results for 13 comparisons, including call counts and dispersion |
| `per_target_scores.npz` | Model-by-metric arrays in the saved development-row order |
| `gates.json`, `seed_checks.json` | Differences against both baselines and Phase 2.6, then sensitivity to initialization |
| `model.pt`, `predictions_dev.npz` | Local checkpoint and signed development predictions with identifiers |

To restore a checkpoint, import `restore_prediction` from
`virtualcell.phase27.ensemble` with the repository's src directory on the Python
path. Pass the checkpoint, the original dataset loaded with `fixed_panel=True`
and an array of distinct held-out row indices. The checkpoint retains the neural
weights, basis, features and XGBoost model. The kernel needs the matched archive
and rebuilds its training state from the recorded training rows. Both original
checkpoints reproduced all development predictions exactly on the local CPU.

## What DES means here

The primary overlap proxy uses the native cell-eval2 overlap function on ranked
lists estimated from the pseudobulk shifts. It is sensitive to the self-coordinate.
The off-target overlap removes it. The older sign statistic is a separate fidelity
diagnostic. See [metric provenance](CELL_EVAL2_COMPATIBILITY.md) for definitions.

If genuine matched DE tables are supplied, the optional command below computes
uncapped overlap directly from those tables. Both must have matched target and
feature keys, log2_fold_change and p_adj (or fdr). Include nonsignificant rows.
Table provenance determines whether the result represents Wilcoxon DE.

```powershell
.\.venv\Scripts\python.exe scripts/score_stage1_de.py --real real.csv --pred pred.csv --out paired_overlap.json
```

No cell-level observations are generated from the aggregate files. The supplied
archives alone cannot certify the organizer's full Stage 1 gate.

