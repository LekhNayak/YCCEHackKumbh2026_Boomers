# Stage 2 engine (live active-learning simulation)

Code: `src/virtualcell/simulation/`, `src/virtualcell/services/simulation_service.py`, config
`configs/simulation.json`, CLIs `scripts/run_simulation.py` and `scripts/benchmark_live_demo.py`.
Schemas for a dashboard: `docs/DASHBOARD_API_CONTRACT.md`. Presenter instructions:
`docs/LIVE_DEMO_GUIDE.md`.

This is an offline computational benchmark. The "Virtual Oracle" is a software object that reveals
labels from the already published Replogle 2022 pseudobulk matrices during a simulated loop. No
experiment is performed or proposed.

## Protocol (enforced in code, not by convention)

| Rule | Where |
|---|---|
| 300 initial labels, 10 rounds x 20 new labels, 200 acquired, 500 final | `SimulationConfig` rejects any other budget; `VirtualOracle` hard limits |
| The default split uses canonical `train` minus the initial 300 as candidates and `dev` for evaluation | `protocol.partitions` |
| Fresh seed (`--seed`) reshuffles **only** `train` and `dev`; `val`, `calib` and the protected `final` rows never enter | `protocol.partitions`, `test_seed_swap_never_unlocks_reserved_rows` |
| A policy sees indices and the labels it has paid for, never hidden labels | name-mangled labels in `oracle.py`; `test_unrevealed_labels_cannot_affect_predictions_or_acquisitions` |
| Each arm (selected policy, every Random seed) owns an independent oracle and labelled set | `engine.Arm` |
| Ridge and Mean are scored on the selected arm's labelled set | `engine._score` |
| ALC-AUC = normalized trapezoid over rounds 1..10, round 0 excluded | `acquisition.replay_auc`, `evaluation.summarize` |
| Live mode never loads the fully supervised Stage 1 checkpoint | `test_live_model_never_loads_a_checkpoint` (patches `torch.load` to fail) |
| A failed or cancelled round closes the run; reads and steps then raise | `Engine.step` catches `BaseException` |
| Replay is read-only and structurally validated (split disjointness, budget, batches, stored summary equals curves) | `simulation_service._validate_replay` |

Replay checks arithmetic, budget, audit and batch consistency. Pass `verify_dataset=True`
to verify the fingerprint and reconstruct the partition from the archive. This
also checks recorded target names. The file remains unauthenticated display data.

## Default for the demo

Use `phase30` with `calibrated_hybrid`. The original `hybrid` comparison below
establishes the reference. On the same six development splits, replacing the
spread term with estimated MAE gave positive ALC-AUC gains over the five-seed
Random average on all 12 dataset/split combinations. Average gains were
+0.00276 on K562 and +0.00424 on RPE1. K562 round-ten PDS was lower than
Random by 0.00513 on average. We chose consistency across splits and explicit
use of the calibrated estimate. On the additional check with split seed 777, the calibrated variant lost
to five-seed Random by 0.01162 on K562 and 0.00851 on RPE1. The default is
a development choice. Performance on newly seeded panels is inconsistent.

## Live models

| `model` | What is refitted every round from visible rows only |
|---|---|
| `phase30` (**default in `configs/simulation.json`**) | Residual-MLP ensemble + kernel ridge (the Phase 3.0 families). Select the MLP weight from {0,.25,.5,.75,1} by out-of-fold PDS with MAE as a tie-break. Fit a non-negative error map to that stack's out-of-fold MAE. Both use only the initial 300 labels. Fixed family settings (12 epochs, magnitude 0.1, kernel defaults), not the tuned Stage 1 hyper-parameters. |
| `phase26` | Phase 2.6 predictor with its Hybrid recipe selection on the initial labels. |

`Engine.settings` records `source: refit_on_initial_labels` and `checkpoint_loaded: false` for both.
The name `phase30` therefore means two different things: the **frozen Stage 1 checkpoint**
(`PredictionService`, trained on all `train` rows) and the **live refit** (this engine, 300 labels).
Stage 1 scores and Stage 2 scores are not comparable.

Policies: `random`, `uncertainty`, `diversity`, `combined`, `coverage`, `variance_reduction`,
`hybrid`, `calibrated_combined` and `calibrated_hybrid`.

Hybrid uses a variance-reduction score with a multiplier of 0.5 plus half
the percentile rank of MLP spread and half the percentile rank of family
disagreement. Calibrated Hybrid replaces the spread rank with the rank of
estimated MAE from initial out-of-fold errors. Both take 16 greedy slots
and four uniform exploration slots. Error estimates include measurement
noise. Pre-query diagnostics are recorded per selected row before
`VirtualOracle.query` is called. Read `get_batch_details(round_index)`
for names, signals, weights, reasons and the marginal gain where applicable.

## Metrics

| Key | Meaning |
|---|---|
| `pds` | cosine PDS with panel target exclusion and midrank ties. Use `--verify-native` for a direct cell-eval2 comparison |
| `mae` | mean absolute error over all output features |
| `des_surrogate` | Phase 2.6 sign-agreement surrogate. **Different from** the Stage 1 `des_overlap_proxy` |
| `delta_pearson_degs` | pseudobulk control-null proxy |

The H5AD files hold pseudobulk, not per-cell data, so the Wilcoxon DE procedure behind the official
DES cannot be run. Official DES awaits an organizer-provided definition.

## Original Hybrid results on six reshuffles of one development archive, five Random seeds each

Splits 101, 202, 303, 404, 505 and 2026 (all six included);
start seed 20261218; Random acquisition seeds 0-4; policy Hybrid. Raw outputs:
`outputs/live_demo/validation/*/benchmark.json`, aggregate `outputs/live_demo/validation/summary.json`
(`scripts/summarize_live_validation.py`). "Gain" = Hybrid ALC-AUC minus mean Random ALC-AUC.

| Model | Dataset | Hybrid ALC | Random ALC | Gain mean ± SD over splits | Splits with gain > 0 | Splits with gain > that split's Random SD | Final-PDS gain mean (splits > 0) |
|---|---|---:|---:|---:|---:|---:|---:|
| phase30 | K562 | 0.6001 | 0.5970 | +0.0031 ± 0.0033 | 5 / 6 | 0 / 6 | -0.0013 (1 / 6) |
| phase30 | RPE1 | 0.5660 | 0.5623 | +0.0037 ± 0.0023 | 6 / 6 | 5 / 6 | +0.0038 (5 / 6) |
| phase26 | K562 | 0.5917 | 0.5903 | +0.0014 ± 0.0027 | 5 / 6 | 1 / 6 | +0.0054 (5 / 6) |
| phase26 | RPE1 | 0.5611 | 0.5576 | +0.0035 ± 0.0029 | 6 / 6 | 4 / 6 | +0.0038 (6 / 6) |

Ridge ALC is 0.03-0.05 lower than Hybrid on every split; Mean is 0.5 by construction.

What this supports and what it does not:

- Hybrid beats the Random average on ALC-AUC in 22 of 24 (model, dataset, split) cells, with small
  gains of 0.001-0.008 PDS. On K562 with Phase 3.0 the mean gain is smaller than the typical
  Random-seed SD (0.0046) and one split is negative. **No statistical significance is claimed.**
- Absolute fidelity differs more than the acquisition gain: Phase 3.0 live is above Phase 2.6 live
  by about +0.008 (K562) and +0.005 (RPE1) ALC-PDS.
- The K562 Phase 3.0 final-round PDS is on average slightly *below* the Random average, so the
  advantage is in learning speed over rounds, not in the end point.
- All splits reshuffle the same `train` + `dev` targets of one archive, so they are not fully
  independent draws from a population of targets.

**Model decision for both policies.** Phase 3.0 becomes the live default: equal or larger acquisition gain on
both datasets (K562 +0.0031 vs +0.0014, RPE1 +0.0037 vs +0.0035), higher absolute PDS, and a shorter
serial run time (below). Phase 2.6 stays selectable and reproduces its historical canonical batches
and PDS curves exactly.

## Uncertainty

`raw` = ensemble spread (a standard deviation, not in MAE units). `calibrated` = estimated MAE from
a non-negative linear map for Phase 3.0 or ridge for Phase 2.6 fitted on the initial out-of-fold errors. Spearman against
held-out per-row absolute error at round 10 (about 300-360 evaluation rows), mean over six splits:

| Model | Dataset | raw ρ | calibrated ρ | Calibrated higher in |
|---|---|---:|---:|---:|
| phase30 | K562 | 0.170 | 0.232 | 5 / 6 splits (tied on 2026) |
| phase30 | RPE1 | 0.156 | 0.299 | 6 / 6 |
| phase26 | K562 | 0.115 | 0.254 | 6 / 6 |
| phase26 | RPE1 | 0.126 | 0.264 | 6 / 6 |

- Calibrated beats raw almost everywhere, so use `calibrated` as the dashboard's headline signal.
- On the Phase 3.0 K562 split 2026 the two are identical. The non-negative fit zeroed the distance
  and family-gap weights, so calibrated is a monotone map of raw (`calibrator_weights` and
  `calibrated_rank_equals_raw` are now recorded in `Engine.settings`; runs made before this change lack
  them). Do not present those two numbers as independent evidence.
- Only the calibrated bins carry `quantile_error` (a mean gap, not a quantile). Raw bins are
  rank-only because spread and MAE have different units.
- Stage 1 (frozen, trained on all ~930 K562 / ~1,080 RPE1 training rows, not 300-500) reaches ρ ≈ 0.357 (K562) and 0.280 (RPE1).
- These are **in-distribution held-out** correlations (held-out targets from the same archive).
  A separate symbol-group holdout tests a narrower shift in feature coverage. External distribution shift remains untested. Correlations of 0.1-0.3 are a ranking aid, not a calibrated probability.

## Runtime (serial, one process, 1 thread, one Random arm, split 2026)

| Run | Wall time | Initialization | Training (selected + random, 10 rounds) | Prediction + scoring | Acquisition (selected) |
|---|---:|---:|---:|---:|---:|
| phase30 K562 | 45.9 s | 9.7 s | 19.6 s | 9.4 s | 4.6 s |
| phase30 RPE1 | 34.0 s | n/m | n/m | n/m | n/m |
| phase26 K562 | 62.6 s | n/m | n/m | n/m | n/m |

(n/m: only the total was measured.) Five Random arms: 123 s (K562) and 86 s (RPE1) for Phase 3.0.
Rounds take about 3.3 s each with one Random arm, so a presenter sees a new curve point every few
seconds. The dataset read is 0.6 s and is cached per service for repeat runs on the same dataset.
Training is the largest share (selected and Random arms are fitted independently). No further
speed-up was attempted: 34-46 s is already comfortable for a live demo and exact reproduction of
earlier runs was preferred over a speed-up that could change floating-point results. The 150-290 s figures in the per-split
`seconds` columns were measured with four processes sharing four cores and are not run times.

Numerical compatibility check after the review changes: Hybrid ALC-AUC for Phase 3.0 K562
(0.6071679578961132) and RPE1 (0.5609891259429859) and Phase 2.6 K562 (0.5952141619617347) match the
earlier runs digit for digit.

## Additional checks

`--split-mode grouped` uses the existing `grouped_holdout` function. It keeps
connected components of shared three-character prefixes, four-character
prefixes and pre-digit stems together. Training and evaluation rows share
none of these keys. Only the original train and dev partitions participate.
Grouping tests the model's dependence on its symbol prior. It cannot establish
generalization to an independent cohort.

With seed 2026 and one Random arm, the Hybrid run held out 319 K562 and
362 RPE1 rows. K562 ALC-AUC was 0.53401 vs Random 0.53514 and Ridge 0.55137.
RPE1 scored 0.51227 vs 0.51311 and 0.52578. Round-ten calibrated error
correlations were 0.038 and 0.263 respectively. The round 10 native PDS
matched exactly and MAE differed by less than 4e-9 for both lines.
Repeating this stress test with Calibrated Hybrid gave 0.53401 for K562
and 0.51190 for RPE1. The corresponding error correlations were 0.038
and 0.252. Both ALC-AUC values fell below the same Random baseline.

`scripts/validate_acquisition.py` rechecks both model versions' archived
replays on every standard split. It runs a new calibrated Hybrid comparison,
reproduces all ten Random 0 batches and all four metric curves, then uses
the five archived Random seeds for paired reporting. It requires the local
per-row replay files including `outputs/live_demo/phase30_2026/`. This is
an offline comparison. The live engine runs its own baseline each time.
See `EVAL_REPORT.md` for results.

## Known limitations

1. The six splits reuse archive rows. Random-seed variation can exceed the K562 advantage.
2. Stage 2 evaluation rows equal the Stage 1 development rows only for split seed 20261218.
3. Native parity is checked on selected rounds. The full loop uses the fast local PDS and MAE implementations.
4. `random_seeds` defaults to one seed for demo speed, so a single-run gain has no SD (`null`). Use
   `--random-seeds 0 1 2 3 4` whenever a claim is made.
5. Services have a lock for one live run, but one `SimulationService` should serve one dashboard session.
6. Checkpoint files are trusted local artifacts: they are hashed for the record but loaded with pickle-backed
   `torch.load`. Do not point the registry at files from untrusted sources.
