# Dashboard API Contract

Python in-process API for the five dashboard pages. There is no HTTP layer. Every method below is a plain Python call that blocks until it returns and returns JSON-serialisable data (dicts, lists, str, int, float, bool, None).

Run from the repo root with the project virtualenv (Windows, CPU only). Set `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` before importing numpy/torch; `scripts/run_simulation.py` does this at the top and the live engine also limits BLAS threads internally.

```python
sys.path.insert(0, "<repo>/src")
from virtualcell.services.prediction_service import PredictionService
from virtualcell.services.simulation_service import SimulationService
from virtualcell.simulation.protocol import SimulationConfig   # optional, for typed config
```

All examples in section 9 are real output from this repo (arrays truncated with `"..."`).

## Current integration notes

Read `get_run_metadata()` for the effective config, fingerprint and fitted settings.
The default is `phase30` with `calibrated_hybrid`, which uses estimated MAE during acquisition. Select `hybrid` for raw ensemble spread. Use `split_mode="grouped"` for the name-group stress test.

| Service method | Returns |
|---|---|
| `PredictionService.list_development_targets()` | Development rows with `index`, stable `key` and display `symbol` |
| `PredictionService.get_predicted_shifts(idx, limit=10)` | Per-row `shifts` sorted by absolute predicted delta. Each entry has `feature_index`, `gene_id`, `symbol`, signed `delta` and `is_self`. Limit 1-100. |
| `SimulationService.get_batch_details(round_index)` | Completed round 1-10, policy and ordered `batch`. Each entry includes position, index, reason, available name, pre-query spread, family gap, estimated MAE, marginal gain and priority weight. Random slots have no priority weight. |
| `SimulationService.verify_native_scores()` | Current live selected arm against native bulk cosine PDS and MAE with absolute differences and a tolerance flag. Run outside the timed loop. |
| `SimulationService.load_replay(path, verify_dataset=True)` | Checks archive identity, reconstructed split and recorded target metadata as well as budgets. Default `False` checks file structure and arithmetic only. Read `partition_verified` on the replay status. |

The JSON excerpts below include historical replays. They can lack newer
metadata and diagnostics. Show unavailable entries as missing. Never infer
a batch explanation from the outcome after the reveal.

## 1. Overview

| | PredictionService | SimulationService |
|---|---|---|
| Purpose | Stage 1: frozen, fully supervised model. Index-based inference, uncertainty, development-set scores | Stage 2: paired active-learning loop (live) or read-only replay of a stored run |
| Construct | `PredictionService()` (cheap, reads `configs/inference.json`) | `SimulationService()` (cheap, loads nothing) |
| State | One dataset + one model at a time (`load_model` replaces it) | One run at a time: idle, live, or replay |
| Heavy calls | `load_model` (reads dataset + checkpoint), `evaluate_development` (~27 s measured) | `initialize_simulation` (fits the model on 300 labels), `run_next_round`, `run_full_simulation` |

Rules:

- One `SimulationService` per dashboard session. It holds mutable state (engine or replay record); two sessions sharing one instance will overwrite each other. Create one `PredictionService` per session too.
- Run calls on one worker per session. The simulation serializes state access and releases its lock between callbacks. A reset or replacement cancels the old loop at the next round boundary. Keep CPU fitting jobs in separate processes if running concurrently.
- `run_full_simulation` calls back after each completed round. With one Random arm, the original CPU measurements were about 34-46 seconds for Phase 3.0. Five Random arms took 86-123 seconds. CPU contention and chart rendering increase these times.
- Mode badge: read `get_simulation_status()["mode"]`. It is one of `"idle"`, `"live"`, `"replay"`. Show LIVE only for `"live"`, REPLAY only for `"replay"`. Never show replay numbers without the REPLAY label; replay is a stored file, not a fresh computation.
- `list_datasets`, `list_policies`, `list_models` on `SimulationService` are static; `PredictionService.list_datasets` is an instance method.

## 2. Configuration

### 2.1 SimulationConfig

Passed as `initialize_simulation(config)` or as keyword overrides `initialize_simulation(dataset="RPE1", model="phase30")`. Not both (`ValueError`). Keyword overrides are applied on top of `configs/simulation.json`. Unknown keywords raise `TypeError`.

| Field | Type | Default | Rule |
|---|---|---|---|
| `dataset` | str | `"K562"` | one of `list_datasets()` = `["K562", "RPE1"]` |
| `split_mode` | str | `"random"` | `random` for the usual partition or `grouped` for a separate holdout by target-symbol groups |
| `model` | str | `"phase30"` | one of `list_models()` = `["phase26", "phase30"]` |
| `policy` | str | `"calibrated_hybrid"` | one of `list_policies()` = `random, uncertainty, diversity, combined, coverage, variance_reduction, hybrid, calibrated_combined, calibrated_hybrid` |
| `split_seed` | int | 20261218 | 0 <= x < 2**32; exactly `int` (no float, no bool). Reshuffles only the train/dev rows; the protected final partition is never used |
| `start_seed` | int | 20261218 | same rule; selects which 300 train rows are the initial labels |
| `random_seeds` | list[int] | `[0]` | non-empty, distinct, each 0 <= x < 2**32. One random-acquisition arm per seed (`random:<seed>`). More seeds = slower run and a meaningful random SD |
| `initial` | int | 300 | enforced: must equal 300 |
| `batch` | int | 20 | enforced: must equal 20 |
| `rounds` | int | 10 | enforced: must equal 10 |

`initial`, `batch`, `rounds` are fixed by the benchmark protocol. Do not render them as editable controls. Any other value raises `ValueError("The benchmark requires 300 initial labels and 10 x 20 queries")`.

### 2.2 Model options

| `model` | What it is | Notes |
|---|---|---|
| `phase26` | Phase 2.6 reference fit from visible labels | MLP seed spread and a separate estimate of reference MAE |
| `phase30` (default) | Live MLP and kernel refit. Both weights and error calibration come from out-of-fold predictions on the first 300 labels. | Uses no Stage 1 checkpoint. The selected weights can assign zero to one family. |

Neither live option uses a checkpoint trained on more than the 300 initial labels plus the labels the loop has bought. The Stage 1 model (`PredictionService`) is a different object: it is trained on the full training partition (926 rows for K562).

## 3. PredictionService

State: `load_model` must be called before any prediction/metadata/development call. Switching dataset drops the loaded model.

Index space: every `idx` is a position in the dataset's target panel (row number, 0-based). Accepted rows: validation, calibration and development partitions. Rejected: training rows and the protected final partition (`ValueError`). `development_indices()` returns the 309 development rows (K562); that is the set the dashboard should offer in the Prediction Explorer.

| Method | Parameters | Returns |
|---|---|---|
| `list_datasets()` | none | `list[str]` |
| `list_models(line)` | `line: str` in `list_datasets()` | `list[{name, cell_line, kind, version}]` |
| `load_model(line, name="phase30", weights=None)` | `name` from `list_models`; `weights: dict[str, float]` only for `name="ensemble"` (member name to non-negative weight, positive sum) | model metadata (below). Replaces any loaded model. Blocking: loads dataset (if the line changed) and checkpoint |
| `get_model_metadata()` | none | model metadata (deep copy) |
| `development_indices()` | none | `list[int]` (sorted, 309 rows for K562) |
| `predict(idx)` | `idx`: 1-D integer array/list, non-empty, unique, in range | prediction result |
| `get_member_predictions(idx)` | same | `dict[member_name, prediction result]` |
| `get_uncertainty(idx)` | same | prediction result plus `estimated_absolute_error`, `signals` |
| `evaluate_development()` | none | development scores (below). About 27 s measured (scores `full`, `mean`, `ridge`) |

Registered models for each line: `phase30` (default, final Stage 1 model), `phase27`, `phase26`, `mlp`, `kernel`, `xgboost` (families of phase30/phase27), `mean`, `ridge` (baselines), `ensemble` (mlp 0.25 + kernel 0.75 by default).

### Model metadata

| Field | Type | Meaning |
|---|---|---|
| `name`, `version`, `kind` | str | registry entry |
| `cell_line` | str | `K562` or `RPE1` |
| `fingerprint` | str | dataset fingerprint the model is bound to |
| `n_features` | int | number of output genes (K562: 8563) |
| `n_train` | int | number of training rows (K562: 926) |
| `uncertainty` | str | `"calibrated estimated MAE"` (phase30), `"family gap"` (phase26/27, ensemble), `"unavailable"` (mean, ridge, single families) |
| `path`, `digest` | str | checkpoint file (repo-relative) and SHA-256. Absent for baselines/families |
| `weights`, `correction` | dict, str | mixture weights and output correction. Present for checkpoint models |
| `components`, `mixture`, `parent`, `family`, `alpha` | | present only for ensemble / family / ridge entries |

### Prediction result

| Field | Type | Meaning |
|---|---|---|
| `cell_line` | str | |
| `feature_order` | list[str] (n_features) | Ensembl gene IDs (ENSG...), column order of every delta row. Identical in every response; cache it client-side |
| `indices` | list[int] | echo of the requested rows |
| `delta` | list[list[float]] (len(indices) x n_features) | predicted expression change per gene, float32 precision, always finite |

Payload is 8563 numbers per row; request rows in small batches for display.

### get_uncertainty result

Prediction result plus:

| Field | Type | Meaning |
|---|---|---|
| `estimated_absolute_error` | list[float] (len(indices)) or `null` | phase30 only: calibrated estimate of the mean absolute error of that row's predicted delta, in delta units. `null` for every other model |
| `signals` | dict[str, list[float]] | per-row diagnostics, each len(indices). phase30: `bootstrap_sd`, `mlp_sd`, `mc_dropout_sd`, `family_gap`, `distance`, `magnitude`. phase26/27/ensemble: `family_gap` only. mean/ridge/single family: `{}` |

### evaluate_development result

```
{"cell_line", "partition": "development", "model": <loaded model name>, "n": 309,
 "scores": {"full": S, "mean": S, "ridge": S}}
```

`full` is the loaded model; `mean` and `ridge` are the baselines fitted on the same training rows. Each `S` has:

| Field | Meaning |
|---|---|
| `mae` | mean absolute error, lower is better |
| `pds_cosine`, `pds_l1` | perturbation discrimination score, 0.5 = chance, 1.0 = perfect. `pds_cosine` is the cell-eval2-compatible one |
| `des_overlap_proxy` | Stage 1 "DES proxy": overlap between predicted and observed significant-gene sets (control-null call). Not official DES. Scale is not comparable to Stage 2 `des_surrogate` |
| `des_offtarget_proxy` | same, excluding the perturbed gene itself |
| `direction_at_de_proxy`, `delta_pearson_degs_proxy` | sign agreement / Pearson on observed significant genes. May be `null` |
| `n_targets`, `n_real_nonempty`, `n_pred_nonempty`, `n_for_direction`, `mean_pred_calls`, `mean_real_calls`, `dispersion_ratio` | counts and a prediction-collapse diagnostic (`dispersion_ratio` near 0 means the model outputs almost the same vector for every target) |

## 4. SimulationService

Lifecycle:

```
idle --initialize_simulation--> live --run_next_round x10--> live (complete)
idle --load_replay-->           replay (read-only)
any  --reset_simulation-->      idle
```

`initialize_simulation` and `load_replay` both call `reset_simulation()` first (discarding any previous run) except that an invalid config raises before the reset, so a bad config leaves the previous run untouched.

| Method | Parameters | Returns / behaviour |
|---|---|---|
| `list_datasets()`, `list_policies()`, `list_models()` | none | `list[str]` |
| `reset_simulation()` | none | status dict (`mode: "idle"`). Always succeeds |
| `initialize_simulation(config=None, **options)` | `SimulationConfig` or keyword overrides (section 2.1) | live status at round 0. Loads the dataset, fits the model on 300 labels, scores round 0. Blocking, about 9-13 s measured in stored runs |
| `load_replay(path)` | path to a JSON written by `export_results` (schema 1) | replay status. Validates split, budget, history and that the stored summary equals the recomputed one. Never fits a model. On any failure the service is left `idle` |
| `run_next_round()` | none | progress event (section 5). Requires a live run that is not complete or failed |
| `run_full_simulation(callback=None)` | `callback(event: dict)` called after each round, on the calling thread | runs remaining rounds (resumes from the current round), then returns `get_baseline_comparison()`. If already complete it returns immediately |
| `get_simulation_status()` | none | status dict (below). Never raises |
| `get_learning_curves()` | none | `{arm: [ {pds, mae, des_surrogate, delta_pearson_degs} per round ]}` |
| `get_evaluation_metrics(arm="selected", round_index=None)` | `arm`: a key of the curves; `round_index`: int, 0 = before any query, `None` = latest scored | one score row (below) |
| `get_acquisition_history()` | none | `{arm: [round record]}` (below) |
| `get_baseline_comparison()` | none | summary (below) |
| `export_results(path=None)` | optional new file path | full run record (schema 1). With a path, writes JSON (`allow_nan=False`) and raises `FileExistsError` if the file exists; parent folders are created |

Read methods work in live and replay mode. In live mode they raise `RuntimeError` if the run has failed. In idle mode they raise `RuntimeError("Initialize a live simulation first. Replay is read-only.")`. `run_next_round` and `run_full_simulation` raise the same error in idle and replay mode.

A live run that has completed 10 rounds is closed: `run_next_round()` raises `RuntimeError("This run is closed. Reset to start another simulation.")`. If a round raises, the engine is marked failed (`failed: true` in status), the oracle may have been debited, and the only way forward is `reset_simulation()`.

### Status

| Field | Live | Replay | Idle | Meaning |
|---|---|---|---|---|
| `mode` | `"live"` | `"replay"` | `"idle"` | |
| `dataset` | yes | yes | no | |
| `round` | 0..10 | `n_rounds` of the file | 0 | rounds completed |
| `labelled` | yes | no | no | labels visible to the selected arm: 300 + 20 x round |
| `complete` | bool | bool | false | all 10 rounds done |
| `failed` | yes | no | no | live run broke; reset required |
| `latest_pds` | yes | no | no | `{arm: float}` for the latest round; arms `selected`, `random:<seed>`..., `ridge`, `mean` |

Check for key presence; replay and idle statuses omit the live-only fields.

### Arms

`selected` (the configured policy), `random:<seed>` for each random seed, and the reference models `ridge` and `mean`. `ridge` and `mean` are fitted on the same labels the selected arm has bought ("ridge and mean share the selected arm's labels"); they are not independent baselines trained on all data. All curves have 11 entries: index 0 is the score with 300 labels (identical for all arms except `ridge`/`mean`, which are scored on their own fit), index k is after round k.

### Score row (get_evaluation_metrics)

| Field | Type | Meaning |
|---|---|---|
| `pds` | float | cosine PDS, see section 6 |
| `mae` | float | mean absolute error over the held-out panel |
| `n_scored` | int | perturbations eligible for `des_surrogate`/`delta_pearson_degs` (>= 10 significant genes after excluding the perturbed gene) |
| `des_surrogate` | float or null | see section 6 |
| `delta_pearson_degs` | float or null | see section 6 |
| `metadata` | dict | `label_status: "held_out"`, `domain_status: "in_domain_or_ood_unverified"`, plus the metric descriptions. Show these strings or equivalent |
| `uncertainty` | dict | only for `selected` and `random:*` arms (not `ridge`/`mean`); section 7 |

### Acquisition history

`{arm: [ {round: int, indices: list[int] (20), labelled: int, diagnostics: dict} ]}` for `selected` and `random:*` arms only. One record per completed round (empty lists right after initialisation). `indices` are panel row positions of the targets bought that round. `diagnostics` is policy-specific and free-form. `hybrid` gives `rule`, `random_slots`, `marginal_gains` (list), `mean_distance`, `symbol_match_rate`; random arms give `{"rule": "random"}`. Do not depend on keys other than `rule`.

### Baseline comparison (get_baseline_comparison, also the return value of run_full_simulation)

| Field | Type | Meaning |
|---|---|---|
| `n_rounds` | int | rounds scored so far (0..10) |
| `complete` | bool | `n_rounds == 10` |
| `metrics` | dict | per metric (`pds`, `mae`, `des_surrogate`, `delta_pearson_degs`); a metric is omitted if any of its values is null |
| `metrics.<m>.curves` | `{arm: list[float]}` | length n_rounds + 1 |
| `metrics.<m>.random_mean_curve`, `random_sd_curve` | list[float or null] | mean and SD over random arms per round. SD entries are `null` with one random seed |
| `metrics.<m>.alc_auc` | `{arm: float}` | ALC-AUC per arm (below). Empty until round 1 is scored |
| `metrics.<m>.random_auc_mean`, `random_auc_sd` | float or null | over random arms; SD is `null` with one random seed |
| `metrics.pds.pds_gain_auc_absolute`, `pds_gain_auc_relative` | float or null | `alc_auc[selected] - random_auc_mean`, and that divided by `|random_auc_mean|`. Only for `pds` |
| `metrics.<m>.final` | `{arm: float}` | round-10 value. Only when complete |
| `metrics.<m>.average_rounds_1_10` | `{arm: float}` | mean over rounds 1-10. Only when complete |
| top level `selected`, `random_mean_curve`, `random_sd_curve`, `alc_auc`, `random_auc_mean`, `random_auc_sd`, `pds_gain_auc_absolute`, `pds_gain_auc_relative`, `final`, `average_rounds_1_10` | | shortcuts to the `pds` entries above |

ALC-AUC: normalised trapezoid area under the curve over rounds 1..10; round 0 is excluded. With scores y1..y10 it is `(0.5*(y1+y10) + y2+...+y9) / 9`, i.e. the average score weighted over the 10 post-query rounds. Higher is better for `pds`, `des_surrogate`, `delta_pearson_degs`; lower is better for `mae` (the service gives no gain field for `mae`, compute the sign yourself). Mid-run values use the rounds available so far and are not comparable to complete runs.

### Export record (export_results / replay file)

Top-level keys: `schema` (1), `mode`, `config`, `fingerprint`, `settings`, `initial_indices`, `pool_indices`, `evaluation_indices`, `curves` (full score rows including uncertainty scatter, large), `history`, `summary` (= baseline comparison), `audit` (per-arm oracle budget checks), `initialization_seconds`, `round_seconds`, `load_seconds`. `settings` is the only place the fitted-model description lives (phase26: `recipe`, `variant`, `epochs`...; phase30: `weights`, `correction`, `epochs`...) if the Overview page wants a model card for the Stage 2 model. The index lists are internal row positions; do not render them as lists. A run exported mid-way is valid and replays as incomplete (`complete: false`).

## 5. Live progress events

`run_next_round()` returns, and `run_full_simulation` passes to `callback`, one dict after each completed round (rounds 1..10; no event for round 0, use the status returned by `initialize_simulation` for that):

| Field | Type | Meaning |
|---|---|---|
| `mode` | `"live"` | |
| `dataset` | str | |
| `round` | int | 1..10 |
| `labelled` | int | 300 + 20 x round |
| `complete` | bool | true on round 10 |
| `failed` | bool | false (a failure raises instead of producing an event) |
| `latest_pds` | `{arm: float or null}` | PDS of every arm at this round |

The callback runs synchronously on the thread executing `run_full_simulation`, after the round has fully finished, so calling read methods inside it is safe. An exception raised by the callback propagates out of `run_full_simulation`; the round that triggered it is already complete and the run can be continued with `run_full_simulation()` again.

Live chart pattern:

```python
def on_round(event):                       # runs on the worker thread
    curves = svc.get_learning_curves()     # {arm: [row]*(event["round"]+1)}
    push_to_ui(event, curves)              # x = 0..round, labels = 300 + 20*x

svc = SimulationService()
push_to_ui(svc.initialize_simulation(dataset="K562", model="phase30"), svc.get_learning_curves())
svc.run_full_simulation(on_round)          # or loop svc.run_next_round() for manual stepping
```

Plot `[row["pds"] for row in curves[arm]]` per arm. `virtualcell.simulation.plotting.plot_learning_curves(curves, path, metric="pds", title="", mode="live")` is an optional matplotlib PNG helper that prints `[LIVE]`/`[REPLAY]` in the title; it is not required for a web chart.

## 6. Metric glossary

Show every metric on this page with its label and direction. All are computed on a held-out evaluation panel (development rows) that the model never trained on.

| Key | Where | Meaning | Range / direction | Label in UI |
|---|---|---|---|---|
| `pds` (Stage 2), `pds_cosine` (Stage 1) | both | cosine perturbation discrimination score, compatible with cell-eval2: how often the predicted profile of a perturbation is closer to its own observed profile than to the others. The perturbed gene's column is excluded | 0.5 = chance (the `mean` baseline scores 0.5), 1.0 = perfect. Higher is better | PDS |
| `mae` | both | mean absolute error between predicted and observed delta, over all genes and perturbations | >= 0, lower is better | MAE |
| `des_surrogate` | Stage 2 | Phase 2.6 sign-agreement surrogate: for each perturbation, the fraction of observed significant genes (control-null test, BH 5%) whose predicted effect has the correct sign, averaged over perturbations with at least 10 such genes | 0..1, 0.5 = chance, higher is better. `null` if no perturbation qualifies | DES (proxy) |
| `delta_pearson_degs` | Stage 2 | Pearson correlation between predicted and observed delta over each perturbation's observed significant genes, averaged. Significance is a pseudobulk control-null proxy, not a per-cell test | -1..1, higher is better. `null` if none qualifies | Delta Pearson on DEGs (proxy) |
| `des_overlap_proxy` | Stage 1 (`evaluate_development`) | Stage 1 "DES proxy": overlap between the predicted and observed ranked significant-gene sets | 0..1, higher is better | DES overlap (proxy) |
| `alc_auc` | Stage 2 | section 4, baseline comparison | same direction as its metric | ALC-AUC |

Required honesty rules:

- Neither `des_surrogate` nor `des_overlap_proxy` is the official DES. They are two different proxies with different definitions and very different numeric scale (K562: about 0.78 vs 0.14). Label both "proxy" and never plot or compare them on one axis.
- `delta_pearson_degs` and `delta_pearson_degs_proxy` use a pseudobulk control-null DEG call, not a per-cell test; label them "proxy".
- `pds` / `pds_cosine` are the only metrics described as cell-eval2-compatible.
- Stage 1 and Stage 2 numbers are not comparable: different models (926 vs 300 initial labels), different partitions of evaluation rows when `split_seed` is not 20261218, and different metric names.
- Report the gap and Random seed count. For one seed there is no SD. Use the six-split evidence in `EVAL_REPORT.md` for broader claims.

## 7. Uncertainty semantics

### Stage 1: `PredictionService.get_uncertainty(idx)`

- `estimated_absolute_error` (phase30 only): a calibrated estimate of that row's mean absolute error, in delta units (observed values around 0.10; the development-set MAE of phase30 is 0.112). Present it as "estimated error", not as a probability or confidence interval.
- `signals`: raw ingredients (`bootstrap_sd`, `mlp_sd`, `mc_dropout_sd`, `family_gap`, `distance`, `magnitude`). They are on different scales; do not average them. `distance` is distance to the training rows in feature space.
- Other models: `estimated_absolute_error` is `null`; show "uncertainty not available" and, where present, `family_gap` (disagreement between model families) only.

### Stage 2: `get_evaluation_metrics(arm, round)["uncertainty"]`

Two blocks, `raw` and `calibrated`. Each is computed over the held-out evaluation panel by comparing the per-perturbation uncertainty `u` with the actual per-perturbation MAE of the prediction:

| Field | Type | Meaning |
|---|---|---|
| `raw` | block | the model's native spread signal (MLP member spread), arbitrary scale |
| `calibrated` | block | an estimated MAE, mapped to MAE units by an error model fitted on the 300 initial labels only (it is not refit as labels are added) |
| `spearman` | float or null | rank correlation between `u` and actual MAE across perturbations. `null` if undefined |
| `calibration_bins` | list (up to 10) | deciles of `u`: `n`, `mean_uncertainty`, `mean_actual_mae`, `quantile_error` (= `mean_actual_mae - mean_uncertainty`, i.e. a mean gap per bin, not a statistical quantile) |
| `scatter` | list | Each point contains `uncertainty` and `actual_mae`. New runs include `index` for alignment. No response vectors are included. |

Read the calibrated bin gap as mean observed MAE minus mean predicted MAE. Raw spread is a ranking signal. New exports give null for its bin gap. Ignore raw bin gaps in older files.

Caveats the page must state:

- Evaluation is on held-out perturbations from the same dataset and same pipeline (in-distribution). Out-of-distribution behaviour is not verified; the service itself tags results `domain_status: "in_domain_or_ood_unverified"`.
- Spearman is modest. In the four stored benchmark runs the final-round values were 0.06-0.28 (raw 0.06-0.24, calibrated 0.14-0.28). That is a weak ranking signal, not a calibrated probability. Never present uncertainty as "X% confidence", never colour-code it as reliable/unreliable, and show `spearman` and the scatter alongside any per-row uncertainty value.
- `calibration_bins` use few points per bin (about 31); expect noisy bins.

## 8. Page to call mapping

| Page | Calls |
|---|---|
| Overview | `PredictionService.list_datasets`, `list_models(line)`, `load_model`, `get_model_metadata`; `SimulationService.get_simulation_status` (mode badge), `get_baseline_comparison` (headline ALC-AUC, gain, final PDS if a run/replay exists). `evaluate_development()` for Stage 1 headline scores: ~27 s, call once on a worker thread and cache the result. `export_results()["settings"]` for a Stage 2 model card |
| Prediction Explorer | `list_datasets`, `list_models`, `load_model(line, name)`, `development_indices()` (row picker), `predict(idx)`, `get_member_predictions(idx)` (e.g. phase30: `mlp` and `kernel`), `get_model_metadata()`. Gene labels for `feature_order` and target names need a source outside the services (section 11) |
| Active Learning Simulation | `SimulationService.list_datasets/list_policies/list_models` (controls), `initialize_simulation(...)`, `run_next_round()` or `run_full_simulation(callback)`, `get_learning_curves()` (chart, per round), `get_simulation_status()` (progress, mode badge), `get_acquisition_history()` (what was bought), `get_baseline_comparison()` (final table), `reset_simulation()`, `load_replay(path)` (REPLAY mode), `export_results(path)` (save) |
| Uncertainty Analysis | Stage 1: `get_uncertainty(idx)`. Stage 2: `get_evaluation_metrics(arm, round_index)["uncertainty"]` for `selected` / `random:*` (spearman, calibration_bins, scatter), `get_learning_curves()` if showing it over rounds |
| Evaluation and Model Comparison | Stage 1: `evaluate_development()` (loaded model vs `mean` vs `ridge`); repeat after `load_model(line, other_name)` to compare registered models (~27 s each, blocking). Stage 2: `get_baseline_comparison()` (selected vs random vs ridge vs mean, ALC-AUC, final, gain), `get_evaluation_metrics(arm, round_index)` (any arm, any round), `get_learning_curves()` |

## 9. Example responses

Real output. `"..."` marks truncated arrays (counts in the string). Replay file: `outputs/live_demo/phase30_2026/K562.json` (phase30, hybrid, split_seed 2026, 5 random seeds). Stage 1: `K562`, `phase30`.

### SimulationService

`get_simulation_status()` before anything is loaded:

```json
{"mode": "idle", "round": 0, "complete": false}
```

`load_replay(path)` / `get_simulation_status()` in replay:

```json
{"mode": "replay", "dataset": "K562", "round": 10, "complete": true}
```

`list_datasets()` -> `["K562", "RPE1"]`; `list_models()` -> `["phase26", "phase30"]`; `list_policies()` -> the 8 names in section 2.1.

`get_learning_curves()` (8 arms: `selected`, `random:0`..`random:4`, `ridge`, `mean`; each has 11 rows, 3 shown for `selected`):

```json
{
  "selected": [
    {"pds": 0.5953536754507629, "mae": 0.11573084443807602, "des_surrogate": 0.7774073595600953, "delta_pearson_degs": 0.5071134271915454},
    {"pds": 0.5995881141512209, "mae": 0.11559660732746124, "des_surrogate": 0.7761151179845779, "delta_pearson_degs": 0.5062753604993236},
    {"pds": 0.6010065985794141, "mae": 0.11501289904117584, "des_surrogate": 0.7790545025805584, "delta_pearson_degs": 0.5130457250777328},
    "... (8 more)"
  ],
  "random:0": ["... 11 rows"],
  "ridge": ["... 11 rows"],
  "mean": [
    {"pds": 0.5, "mae": 0.11975681781768799, "des_surrogate": 0.7634209079257398, "delta_pearson_degs": 0.45365886879857936},
    "... (10 more)"
  ]
}
```

`get_baseline_comparison()` (only the `pds` metric is shown in full; `mae`, `des_surrogate`, `delta_pearson_degs` have the same shape without the two `pds_gain_*` fields; the top-level keys after `metrics` repeat the `pds` entries):

```json
{
  "n_rounds": 10,
  "complete": true,
  "metrics": {
    "pds": {
      "curves": {
        "selected": [0.5953536754507629, 0.5995881141512209, 0.6010065985794141, "... (8 more)"],
        "random:0": [0.5953536754507629, 0.5993359391417643, 0.6018156600680872, "... (8 more)"],
        "ridge": [0.5692535619720086, 0.569032908838734, 0.5688858067498844, "... (8 more)"],
        "mean": [0.5, 0.5, 0.5, "... (8 more)"],
        "...": "random:1 to random:4 omitted"
      },
      "random_mean_curve": [0.5953536754507629, 0.5963875929895347, 0.5991783297608541, "... (8 more)"],
      "random_sd_curve": [0.0, 0.0028239566721370616, 0.003915838117525435, "... (8 more)"],
      "alc_auc": {
        "selected": 0.6071679578961132, "random:0": 0.6060921279367881, "random:1": 0.5995834442436384,
        "random:2": 0.6037028864698768, "random:3": 0.6021822478133158, "random:4": 0.6090405908367074,
        "ridge": 0.5679430691566615, "mean": 0.5
      },
      "random_auc_mean": 0.6041202594600652,
      "random_auc_sd": 0.0036266619572735185,
      "pds_gain_auc_absolute": 0.0030476984360480186,
      "pds_gain_auc_relative": 0.005044853881861057,
      "final": {"selected": 0.6087189509519606, "random:0": 0.6131215063253898, "ridge": 0.5659122430967091, "mean": 0.5, "...": "random:1 to random:4 omitted"},
      "average_rounds_1_10": {"selected": 0.6068665153616609, "ridge": 0.5678960198377674, "mean": 0.5, "...": "random arms omitted"}
    },
    "mae": {"...": "same shape, no pds_gain_* fields"},
    "des_surrogate": {"...": "same shape"},
    "delta_pearson_degs": {"...": "same shape"}
  },
  "selected": ["... same as metrics.pds.curves.selected"],
  "random_mean_curve": ["..."], "random_sd_curve": ["..."],
  "alc_auc": {"...": "same as metrics.pds.alc_auc"},
  "random_auc_mean": 0.6041202594600652, "random_auc_sd": 0.0036266619572735185,
  "pds_gain_auc_absolute": 0.0030476984360480186, "pds_gain_auc_relative": 0.005044853881861057,
  "final": {"...": "..."}, "average_rounds_1_10": {"...": "..."}
}
```

(The `"...": "..."` keys above are documentation placeholders, not present in real responses. Here the gain, 0.0030, is smaller than `random_auc_sd`, 0.0036.)

`get_evaluation_metrics()` (arm `selected`, latest round; bins and scatter truncated, 10 bins and 309 points in the real response):

```json
{
  "pds": 0.6087189509519606,
  "mae": 0.11476496607065201,
  "n_scored": 236,
  "des_surrogate": 0.7828368258594951,
  "delta_pearson_degs": 0.5211292823753494,
  "metadata": {
    "label_status": "held_out",
    "domain_status": "in_domain_or_ood_unverified",
    "pds": "cell-eval2-compatible cosine PDS",
    "des_surrogate": "Phase 2.6 sign agreement proxy",
    "delta_pearson_degs": "pseudobulk control-null proxy"
  },
  "uncertainty": {
    "raw": {
      "spearman": 0.23776187726798825,
      "calibration_bins": [
        {"n": 31, "mean_uncertainty": 0.00856469941115187, "mean_actual_mae": 0.08674900233745575, "quantile_error": 0.07818430292630388},
        {"n": 31, "mean_uncertainty": 0.02028077972992774, "mean_actual_mae": 0.11066655069589615, "quantile_error": 0.0903857709659684},
        "... (8 more)"
      ],
      "scatter": [
        {"uncertainty": 0.023890120908617973, "actual_mae": 0.09975232928991318},
        {"uncertainty": 0.03464218229055405, "actual_mae": 0.08587586879730225},
        "... (307 more)"
      ]
    },
    "calibrated": {
      "spearman": 0.23776187726798825,
      "calibration_bins": [
        {"n": 31, "mean_uncertainty": 0.09109518573746181, "mean_actual_mae": 0.08674900233745575, "quantile_error": -0.0043461834000060595},
        {"n": 31, "mean_uncertainty": 0.10134654740581314, "mean_actual_mae": 0.11066655069589615, "quantile_error": 0.009320003290083007},
        "... (8 more)"
      ],
      "scatter": [
        {"uncertainty": 0.10450465667107062, "actual_mae": 0.09975232928991318},
        {"uncertainty": 0.11391251893451883, "actual_mae": 0.08587586879730225},
        "... (307 more)"
      ]
    }
  }
}
```

For `arm="ridge"` or `"mean"` the same row has no `uncertainty` key.

`get_acquisition_history()` (arms `selected`, `random:0`..`random:4`; 10 records each, 2 shown for `selected`, one for `random:0`; `indices` has 20 entries):

```json
{
  "selected": [
    {"round": 1, "indices": [947, 441, 491, "... (17 more)"], "labelled": 320,
     "diagnostics": {"rule": "hybrid", "random_slots": 4,
                     "marginal_gains": [0.5765247141259697, 0.4242529899815661, 0.4379360617391725, "... (13 more)"],
                     "mean_distance": 0.5257626175880432, "symbol_match_rate": 0.95}},
    {"round": 2, "indices": [1568, 373, 861, "... (17 more)"], "labelled": 340,
     "diagnostics": {"rule": "hybrid", "random_slots": 4,
                     "marginal_gains": [0.3024665511557226, 0.2585797394823583, 0.22796797692468812, "... (13 more)"],
                     "mean_distance": 0.5410832166671753, "symbol_match_rate": 0.65}},
    "... (8 more)"
  ],
  "random:0": [
    {"round": 1, "indices": [1977, 1928, 548, "... (17 more)"], "labelled": 320, "diagnostics": {"rule": "random"}},
    "... (9 more)"
  ],
  "random:1": ["... 10 records"]
}
```

`export_results()` top-level `settings` and one `audit` entry (same replay file; `config.random_seeds` is `[0, 1, 2, 3, 4]`):

```json
{
  "settings": {"fold_seed": 1701, "folds": 3, "noise": 0.5, "acquisition_seed": 8305, "exploration_fraction": 0.2,
               "weights": {"mlp": 0.25, "kernel": 0.75}, "correction": "raw",
               "calibration_target": "initial OOF stack MAE", "model_seed": 20261218,
               "mlp_magnitude": 0.1, "kernel": "family defaults", "epochs": 12,
               "baseline_labels": "ridge and mean share the selected arm's labels"},
  "audit": {"selected": {"rounds_completed": 10, "labels_revealed": 200, "batch_size": 20, "total_budget": 200,
                         "all_batches_exact_size": true, "no_duplicate_labels": true,
                         "all_within_pool": true, "budget_respected": true},
            "...": "one entry per arm"},
  "initialization_seconds": 9.0181362000003,
  "load_seconds": 0.2892851999786217
}
```

The live status and callback shape is documented in sections 4 and 5. The CLI uses this callback every round.

### PredictionService

`list_datasets()` -> `["K562", "RPE1"]`.

`list_models("K562")` (9 entries: phase30, phase27, phase26, mlp, kernel, xgboost, mean, ridge, ensemble):

```json
[
  {"name": "phase30", "cell_line": "K562", "kind": "phase30", "version": "3.0"},
  {"name": "phase27", "cell_line": "K562", "kind": "phase27", "version": "2.7"},
  {"name": "phase26", "cell_line": "K562", "kind": "phase26", "version": "2.6"},
  "... (6 more)"
]
```

`load_model("K562", "phase30")` / `get_model_metadata()`:

```json
{
  "name": "phase30", "version": "3.0", "kind": "phase30", "cell_line": "K562",
  "fingerprint": "79766954:620e1b0352f02d0f",
  "n_features": 8563, "n_train": 926,
  "uncertainty": "calibrated estimated MAE",
  "path": "checkpoints/phase30/K562/model.pt",
  "digest": "6abd7ad408a61d72c384e22619238aa67b357e7e318f6cfa74130d986c846ac1",
  "weights": {"mlp": 0.25, "kernel": 0.75},
  "correction": "gain_1.10"
}
```

`development_indices()` -> 309 ints starting `[0, 11, 17, 22, 27, ...]`.

`predict([0, 11])` (`feature_order` has 8563 entries, each `delta` row 8563 floats):

```json
{
  "cell_line": "K562",
  "feature_order": ["ENSG00000237491", "ENSG00000228794", "ENSG00000188976", "... (8560 more)"],
  "indices": [0, 11],
  "delta": [
    [0.053684160113334656, 0.009015610441565514, -0.03733190894126892, "... (8560 more)"],
    [0.03703232854604721, 0.013227581977844238, -0.07772830873727798, "... (8560 more)"]
  ]
}
```

`get_uncertainty([0, 11])` (adds to the prediction result above; `feature_order` and `delta` as in `predict`):

```json
{
  "estimated_absolute_error": [0.10062502324581146, 0.10177789628505707],
  "signals": {
    "bootstrap_sd": [0.014749366790056229, 0.009505325928330421],
    "mlp_sd": [0.025223184376955032, 0.028962701559066772],
    "mc_dropout_sd": [0.020871037617325783, 0.03456472232937813],
    "family_gap": [0.02907361462712288, 0.020398786291480064],
    "distance": [0.49078047275543213, 0.7645127773284912],
    "magnitude": [0.028246117755770683, 0.026240916922688484]
  }
}
```

`get_member_predictions([0, 11])` (each member without `feature_order` shown for brevity; the real response includes it):

```json
{
  "mlp": {"cell_line": "K562", "indices": [0, 11],
          "delta": [[0.02169455587863922, -0.001083226758055389, -0.03236176073551178, "... (8560 more)"],
                    [0.012798335403203964, -0.02523571252822876, -0.05947257950901985, "... (8560 more)"]]},
  "kernel": {"cell_line": "K562", "indices": [0, 11],
             "delta": [[0.06483345478773117, 0.011522035114467144, -0.04238370805978775, "... (8560 more)"],
                       [0.04761482775211334, 0.02467828243970871, -0.08231210708618164, "... (8560 more)"]]}
}
```

`evaluate_development()` (27 s; `mean` and `ridge` have the same keys):

```json
{
  "cell_line": "K562", "partition": "development", "model": "phase30", "n": 309,
  "scores": {
    "full": {
      "mae": 0.11248096065465144, "pds_cosine": 0.6674862354474005, "pds_l1": 0.612333459420838,
      "des_overlap_proxy": 0.14395661050799854, "des_offtarget_proxy": 0.07503773124738113,
      "direction_at_de_proxy": 0.7587942619963767, "delta_pearson_degs_proxy": 0.48620349223932,
      "n_targets": 309, "n_real_nonempty": 293, "n_pred_nonempty": 284, "n_for_direction": 215,
      "mean_pred_calls": 194.94498381877023, "mean_real_calls": 540.6051779935275,
      "dispersion_ratio": 2.0456182956695557
    },
    "mean": {"mae": 0.11259967202739528, "pds_cosine": 0.4999999999999999, "pds_l1": 0.5, "des_overlap_proxy": 0.0, "...": "..."},
    "ridge": {"mae": 0.11297631233538344, "pds_cosine": 0.5667213045853823, "pds_l1": 0.5378682805867272, "des_overlap_proxy": 0.020555383556043024, "...": "..."}
  }
}
```

Other models, same indices: `phase26` and `ensemble` give `estimated_absolute_error: null` and `signals: {"family_gap": [...]}`; `mean`, `ridge`, `mlp` give `null` and `{}`.

## 10. Error catalogue

All messages below were triggered against this code. Exception classes are the Python builtins; catch them and show the message.

### PredictionService

| Trigger | Exception | Message |
|---|---|---|
| `predict` / `get_member_predictions` / `get_uncertainty` / `get_model_metadata` / `development_indices` / `evaluate_development` before `load_model` | `RuntimeError` | `Load a model before requesting predictions.` |
| `list_models` or `load_model` with unknown line (e.g. `"HeLa"`) | `ValueError` | `Unknown dataset: HeLa` |
| `load_model` with unknown model name | `ValueError` | `Cyclic or unknown model 'nope'` |
| `load_model(..., weights=...)` for a non-ensemble | `ValueError` | `Weights are only accepted for configurable ensembles` |
| `idx` float, string, 2-D, or an empty list (numpy dtype is not integer) | `ValueError` | `idx must be a one-dimensional integer array` |
| `idx` empty integer array | `ValueError` | `Expected a nonempty vector of integer panel indices` |
| `idx` negative, >= number of targets, or containing duplicates | `ValueError` | `Duplicate or invalid row index` |
| `idx` contains a training or protected final row | `ValueError` | `Training and protected final rows are excluded` |

Not triggered (from code): `load_model` can raise `ValueError("Incompatible cell line or dataset fingerprint")` / `("Target or feature order mismatch")` if the data file or order differs from `configs/inference.json`, and `FileNotFoundError` if a checkpoint is missing. Output validation raises `ValueError("Invalid model output shape or non-finite values")`.

### SimulationService

| Trigger | Exception | Message |
|---|---|---|
| `run_next_round`, `run_full_simulation`, `export_results`, or any read in idle mode; `run_*` in replay mode | `RuntimeError` | `Initialize a live simulation first. Replay is read-only.` |
| `initialize_simulation` with both `config` and keywords | `ValueError` | `Specify either a SimulationConfig or keyword options` |
| unknown dataset or model | `ValueError` | `Unknown dataset or live model` |
| unknown policy | `ValueError` | `Expected a policy in ('random', 'uncertainty', ...)` (full tuple in message) |
| `initial`/`batch`/`rounds` not 300/20/10 | `ValueError` | `The benchmark requires 300 initial labels and 10 x 20 queries` |
| seed negative, >= 2**32, float or bool | `ValueError` | `Seeds must be unsigned 32-bit integers` |
| `random_seeds` empty | `ValueError` | `Specify at least one random seed` |
| `random_seeds` with duplicates | `ValueError` | `Random seeds must be distinct` |
| unknown keyword option | `TypeError` | `SimulationConfig.__init__() got an unexpected keyword argument 'foo'` |
| `load_replay` file missing | `FileNotFoundError` | `[Errno 2] No such file or directory: '<path>'` |
| `load_replay` file not JSON | `json.JSONDecodeError` (a `ValueError`) | `Expecting value: line 1 column 1 (char 0)` |
| `load_replay` `schema != 1` or `mode` not live/replay | `ValueError` | `Unsupported replay format` |
| `load_replay` file lacking a required key | `ValueError` | Unsupported replay file |
| `load_replay` arms inconsistent with `config.random_seeds` | `ValueError` | `Missing baseline or inconsistent arms` |
| `load_replay` summary differs from curves | `ValueError` | `Stored summary does not match curves` |
| `load_replay` batch contains an evaluation/unavailable row | `ValueError` | `Bad batch in selected, round 1` |
| `load_replay` config violates protocol | `ValueError` | `The benchmark requires 300 initial labels and 10 x 20 queries` |
| `load_replay` split invalid | `ValueError` | `Invalid split in replay` (from code) |
| `get_evaluation_metrics` with `round_index` < 0, >= scored rounds, or non-int (including `1.0`) | `ValueError` | `Round has not been scored` |
| `get_evaluation_metrics` with unknown arm | `ValueError` | Unknown arm and available choices |
| `export_results(path)` where `path` exists | `FileExistsError` | `[Errno 17] File exists: '<path>'` |
| `run_next_round` on a completed or failed live run | `RuntimeError` | `This run is closed. Reset to start another simulation.` (from code, `tests/test_live_engine.py`) |
| read on a failed live run | `RuntimeError` | `Reset failed simulation before reading results` (from code) |
| `export_results` on a failed live run | `RuntimeError` | `Simulation failed during a round. Reset before running again.` (from code) |

A failed replay load leaves the service idle. Invalid initialization options leave the current run in place.

## 11. Limitations and dashboard obligations

- No HTTP server. Wrap the services yourself and respect section 1 (one instance per session, single worker thread).
- Windows, CPU only. Live fits are slow; the CPU is shared with anything else running.
- JSON NaN policy: Stage 2 score rows, summaries and exports convert any non-finite number to `null`, and files are written with `allow_nan=False`. Expect `null` in `des_surrogate`, `delta_pearson_degs`, `spearman`, `random_auc_sd`, `random_sd_curve` entries, `pds_gain_auc_relative` and `latest_pds`; render it as "n/a", never as 0. Stage 1 prediction values are always finite (non-finite output raises); `estimated_absolute_error` is `null` when unavailable. Do not call `JSON.parse` on anything but strict JSON.
- Protected final partition: never exposed. Stage 1 rejects its rows, Stage 2 never reads them even with a changed `split_seed`. The dashboard must not load the dataset file or `virtualcell.services.datasets.load_dataset` to read labels, and must not present the final partition as available.
- Use `list_development_targets()` for Stage 1 names, `get_predicted_shifts` for signed changes and `get_batch_details` for Stage 2 names and reasons. Older replays may have indices only.
- Stage 1 and Stage 2 index sets are different partitions. Stage 2 initial labels and acquisition pools are training-partition rows, which `PredictionService` rejects. Stage 2 evaluation rows equal `development_indices()` only when `split_seed` is 20261218; the stored demo replays use `split_seed` 2026, so their evaluation rows are a different set. Do not link a Stage 2 acquired row to a Stage 1 prediction.
- Stage 2 uses 300 initial labels and 200 acquired ones (10 x 20) only; it is a retrospective replay over archived labels (`VirtualOracle`), not a wet-lab loop. Say "simulated oracle" in the UI.
- Effect sizes are small: selected-vs-random PDS gain is within about 0.004 of PDS ALC-AUC in the stored runs (section 6). Show the numbers; do not use language implying a clear win.
- PDS and MAE use bulk profiles. Differential-expression metrics are proxies. Keep sign agreement distinct from overlap.
- `replay` files are trusted local JSON validated for structure and split, not authenticated. Only pass paths the dashboard itself controls.
- Payload size: a replay file is 3-4 MB (full score rows with scatter); `get_learning_curves()` strips that down to four numbers per row and is the right call for charts.
