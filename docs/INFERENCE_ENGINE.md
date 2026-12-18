# Inference engine (Stage 1 serving)

Index-based inference over the frozen Stage 1 checkpoints. Code: `src/virtualcell/inference/`,
`src/virtualcell/services/prediction_service.py`, config `configs/inference.json`,
CLI `scripts/run_inference.py`.

## What it is and is not

- Predictions are **normalized expression shifts** (delta vs control) for a perturbation target, one
  row per target, one column per output feature (K562: 2,057 x 8,563; RPE1: 2,393 x 8,747).
  The data are already normalized pseudobulk; nothing is normalized a second time.
- Inference is **transductive and index-based**: a request names panel row positions, not gene
  names or arbitrary feature vectors. A checkpoint needs its matching H5AD in `data/`.
- Rows of the canonical `train` and the protected `final` partitions are rejected
  (`PredictorAdapter._idx`). Allowed rows are `val`, `calib`, `dev`. `val` and `calib` rows were used
  for Phase 3.0 correction and uncertainty calibration, so predictions there are in-sample for those
  scalars; use `development_indices()` (the `dev` partition) for any reported number.
- The protected `final` partition is never scored by this engine.

## Model registry

`ModelRegistry.load(name, data, weights=None)` validates, in order: dataset fingerprint, the SHA-256
of target/feature order (`configs/inference.json` `panels`), repository-local checkpoint path, and
the supervised training rows stored in the checkpoint.

| name | kind | meaning |
|---|---|---|
| `phase30` | checkpoint | frozen Stage 1 model: 25% residual-MLP ensemble + 75% tuned kernel ridge (XGBoost weight 0). K562 `gain_1.10`, RPE1 `raw` |
| `phase27`, `phase26` | checkpoint | earlier frozen models (kept for comparison) |
| `mlp`, `kernel`, `xgboost` | family | one member of a parent checkpoint |
| `mean`, `ridge` | baseline | Perturbation-Mean; Ridge-Linear (alpha 10) refit on canonical train rows |
| `ensemble` | mixture | configurable weights over registered models, e.g. `{"mlp":0.25,"kernel":0.75}`; weights are finite, non-negative, positive sum |

New versions are added with `ModelRegistry.register(name, spec)` (name, `kind`, `version` required;
duplicates rejected unless `replace=True`). Every `metadata` dict carries name, version, kind, cell
line, fingerprint, `n_features`, `n_train`, checkpoint path + SHA-256, and the weights/correction in use.
`load_reference(path, data)` re-loads a saved metadata JSON and refuses a mismatch.

## Uncertainty

`get_uncertainty(idx)` returns `estimated_absolute_error` (Phase 3.0 calibrated estimate of per-row
MAE) plus raw `signals` (e.g. MLP spread, family gap). It is a **ranking signal**: Spearman against
held-out error is about 0.36 (K562) and 0.28 (RPE1) on the Stage 1 development rows. It is not a
probability and not verified out of distribution.

## Dashboard queries

Use `list_development_targets()` to get stable keys and display symbols.
`get_predicted_shifts(indices, limit=10)` returns a compact list of the
largest signed predicted shifts per row, with output identifiers and a self
flag. A custom `ensemble` averages the chosen member outputs. It does not
inherit the frozen stack's correction or calibrated error estimator. Use
`phase30` for the published scores. XGBoost comes from Phase 2.7.

## Python use

```python
from virtualcell.services.prediction_service import PredictionService
s = PredictionService()
s.load_model("K562", "phase30")          # switches dataset, restores checkpoint
idx = s.development_indices()[:5]
out = s.get_uncertainty(idx)             # delta, estimated_absolute_error, signals
s.evaluate_development()                 # PDS / MAE / overlap-proxy vs mean and ridge
```

Full schemas and errors: `docs/DASHBOARD_API_CONTRACT.md`.

## CLI

```powershell
$env:OMP_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"; $env:OPENBLAS_NUM_THREADS="1"; $env:POLARS_MAX_THREADS="1"
.\.venv\Scripts\python.exe -B scripts/run_inference.py --line K562 --model phase30
.\.venv\Scripts\python.exe -B scripts/run_inference.py --line RPE1 --model phase30 --evaluate
.\.venv\Scripts\python.exe -B scripts/run_inference.py --line K562 --model ensemble --weights '{"mlp":0.5,"kernel":0.5}'
```

`--evaluate` scores the `dev` partition with the native cell-eval2 bulk PDS and MAE and the
**overlap DES proxy**. That proxy is not the official DES: the pseudobulk files have no per-cell
distributions for the Wilcoxon procedure. See `docs/CELL_EVAL2_COMPATIBILITY.md`.

## Verified

Both frozen checkpoints reproduce their archived development predictions and original scores
through this service (`tests/test_model_registry.py`, `tests/test_prediction_service.py`).
