# MED-01 live demo guide

Run from the repository root in PowerShell. Everything runs locally on CPU. The
two H5AD archives must already be in `data/`. A fresh clone excludes the datasets,
weights and individual replay JSON files. Use the prepared machine for the demo.

## 1. Check Stage 1

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -B scripts/run_inference.py --line K562
& $py -B scripts/run_inference.py --line RPE1
```

These commands load the frozen Phase 3.0 checkpoints and show estimated error
for the first two development targets. Add `--output predictions.json` for full
signed shifts. Add `--evaluate` instead of specifying rows to recompute native
bulk PDS and MAE plus the overlap proxy against Mean and Ridge. Run that longer
check before the timed slot.

## 2. Start a fresh live loop

Ask the judges for a dataset and an integer seed between 0 and 4294967295.
This command prompts for both, then runs a real loop. Use a new output name
for each run. The timestamp below keeps earlier runs intact.

```powershell
$py = ".\.venv\Scripts\python.exe"
$line = (Read-Host "K562 or RPE1").Trim().ToUpperInvariant()
$seed = Read-Host "Split seed"
$base = "outputs/live_demo/profile/" + $line + "_" + (Get-Date -Format "yyyyMMdd_HHmmss")
& $py -B scripts/run_simulation.py --line $line --seed $seed --model phase30 --policy calibrated_hybrid --view "$base.html" --plot "$base.png" --output "$base.json"
```

Open the local file URL printed at round zero. The HTML refreshes every two
seconds while a live run is incomplete. It stops refreshing at round 10.
The upper chart plots the selected policy, Random, Ridge-Linear and Mean.
The lower chart shows selected minus Random by round. Green indicates the
better side of zero. The terminal also prints each completed point. Choose
`--metric mae` for an error plot. The terminal summary always reports PDS.

Run the block again with another line or seed to swap the oracle. In the
Python service, call `initialize_simulation(dataset=..., split_seed=...)`
on the same instance. It resets the previous run before fitting a new one.
Only training and development targets are reshuffled. The reserved final
partition stays locked. A different `--start-seed` changes the initial 300
within a given split.

## 3. Explain what the audience sees

- Round 0 starts from 300 visible archived responses. Each round reveals
  20 new stored labels. Each arm ends with 500 distinct labelled targets.
- Calibrated Hybrid uses estimated absolute error, model disagreement and
  expected variance reduction. Four of the 20 slots are uniform exploration.
  Select `--policy hybrid` for the original ensemble-spread variant.
- Random refits the same predictor on independently drawn batches. Ridge
  and Mean use the selected policy's batches. All arms share the same
  starting labels and evaluation panel.
- The score is mean area over rounds 1 through 10. A win in the last round
  alone does not establish a win over the full curve.
- A single Random arm is the fast presentation setting. Cite the paired
  five-seed results in `EVAL_REPORT.md` for performance claims. The six
  development splits were positive. The subsequent run on seed 777 lost on
  both lines. Show the new run as it happens, including negative gaps.
- Estimated MAE includes noise. Only the symbol-group stress test holds out
  entire name groups. Neither test establishes external generalization.

## 4. Rehearse both datasets and check the evaluator

```powershell
$dir = "outputs/live_demo/check_" + (Get-Date -Format "yyyyMMdd_HHmmss")
& $py -B scripts/benchmark_live_demo.py --seed 2026 --verify-native --output $dir
& $py -B scripts/run_simulation.py --replay "$dir/K562.json" --verify-dataset --view "$dir/replay.html"
```

The benchmark switches datasets in one process, validates both budgets,
compares the final selected scores to native cell-eval2, and checks replay
consistency. Add `--random-seeds 0 1 2 3 4` for the slower repeated baseline.
Use `--split-mode grouped` for a separate symbol-group stress test.

Replay is for review. It displays a recorded result with a REPLAY badge and
cannot advance a round. If the live run fails, capture the terminal error
and restart with a new filename. Do not present a replay as a live score.

## Troubleshooting

- Missing Stage 1 weights affect frozen inference. Live training only needs
  the archives, configs and Python dependencies.
- A rejected query may be a training or protected final row. Choose rows
  from `PredictionService.list_development_targets()`.
- If a browser does not reload local files automatically, use refresh.
  The terminal prints the same round numbers.
- Run one demonstration at a time. Allow roughly a minute per loop on this
  machine with one Random seed, plus process startup. Other CPU work can
  lengthen the run.
