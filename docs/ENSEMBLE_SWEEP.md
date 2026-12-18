# Stage 2 ensemble comparison

This experiment asks whether fixing or limiting the MLP weight improves the ten-round learning curve relative to the live dynamic selector. It leaves the default selector and the Stage 1 checkpoint unchanged.

## Prediction weights

Each entry gives the MLP share. Kernel ridge gets the remaining share.

| Configuration | K562 | RPE1 |
|---|---:|---:|
| `dynamic` | Select from 0%, 25%, 50%, 75%, 100% | Same |
| `stage1_ratio` | 25% | 25% |
| `dataset_average` | 45% | 0% |
| `conservative` | 25% | 10% |
| `capped` | Select from 0%, 25%, 50% | Same |
| `kernel_only` | 0% | 0% |

The dataset averages are fixed, rounded values derived from earlier runs. Dynamic and capped select once on out-of-fold predictions for the 300 initially visible rows. They maximize PDS, breaking ties by lower MAE and then smaller MLP share. Capped repeats the search on the allowed grid. For each different weight the engine fits a separate uncertainty calibrator using the corresponding out-of-fold errors. The live engine refits the predictors after each batch and keeps the ratio fixed. Even with a 0% MLP prediction weight, calibrated Hybrid can use MLP spread and disagreement to choose queries.

## Paired experiment

`configs/ensemble_sweep.json` fixes seven historical split seeds (777, 101, 202, 303, 404, 505, 2026) and five fresh seeds (11003, 23003, 37003, 47003, 59003). Only the original training and development rows are reshuffled. The original final set stays locked. Fresh splits reuse the same underlying datasets, so rows can overlap across seeds. Treat the results as repeated development splits.

* The six configurations share each split, the initial labels, the evaluation panel and the acquisition budget of 10 rounds of 20. The selected trajectories use calibrated Hybrid and independent simulated oracles for each distinct prediction ratio.
* Uniform Random uses seeds 0 through 4. Each Random trajectory queries the same rows for every ratio. The engine shares the component fits on those identical rows and scores each mixture separately. Identical ratios within a split share a deterministic trajectory and count as a tie.
* Historical results are recalculated using all five Random seeds. Where old live JSON is available, the split record checks the original partitions, query batches and PDS curves for the arms that existed previously. The older six-split experiment used only Random seed 0.

## Run and inspect

From the repository root with the Python environment activated, use the following commands individually.

```powershell
python scripts/ensemble_jobs.py start
python scripts/ensemble_jobs.py status
python scripts/ensemble_jobs.py report
python scripts/ensemble_jobs.py resume
```

The supervisor starts two CPU workers when memory permits. Use `start --sequential` to run one at a time. The other commands default to the most recent run and support `--run RUN_ID`. Status reads progress without fitting. Report refreshes the combined summary from complete split files. Resume checks the source and protocol hashes, skips verified complete splits and restarts any interrupted split.

For one ordinary live simulation, use e.g. `python scripts/run_simulation.py --line K562 --ensemble stage1_ratio --seed 777 --random-seeds 0 1 2 3 4`.

## Reading the output

Within `outputs/ensemble_sweep/<run>/`, each dataset has a progress file, one JSON record per finished split, and updated tables after each split. The supervisor creates a combined report when both workers finish. Check the job state and split counts before citing the results. A complete run has 12 splits per dataset and 144 rows in the combined `per_seed.csv`.

* `comparison.md` shows the fresh, historical and pooled results separately. Use the fresh rows to assess whether a change carries over.
* `pds_auc` averages performance over the round 1–10 curve using the engine's normalized area calculation. Round 0 is excluded. `vs_dynamic` subtracts the current selector's PDS ALC-AUC on the same split.
* `gain` subtracts that mixture's mean Random ALC-AUC. `gain_vs_dynamic` measures how much this advantage changes compared with dynamic. Positive values favor the candidate. Stronger predictions can improve both Random and selected scores, so check both differences.
* `summary.csv` and `summary.json` include win counts, across-split standard deviations, Ridge-Linear performance on the selected rows, MAE and final uncertainty correlation. Lower MAE is better. `sign_proxy` and `pearson_proxy` are final-round internal fidelity proxies. Neither is an official DES score.
* `split_<seed>.json` preserves the selected and Random batches, audit records, weights, calibration and round scores. Inspect `parity` on historical splits before comparing with old reports. A missing old replay leaves the check unavailable.
