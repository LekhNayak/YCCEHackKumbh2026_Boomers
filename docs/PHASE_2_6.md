# Phase 2.6 — active learning and fidelity

## Why run another comparison?

The corrected K562 runs in `outputs/phase25/run_20261218T083202Z` show a small,
unstable advantage for uncertainty sampling. Its PDS area margin over random
was +0.00370 on one starting subset and −0.00030 on the other. On the first
subset its last-round DES and delta Pearson proxies were 0.7297 and 0.3912.
The same five random runs averaged 0.7398 and 0.4150. High prediction error on
one row may provide little information about the rest of the pool.

The next comparison tests three ideas on both existing archives. The primary
policy is fixed in `configs/phase26.json` before the run. The others are
exploratory comparisons. No external datasets or annotations are used.

| Policy | Question | Batch rule |
|---|---|---|
| Variance reduction (primary) | Which example could reduce uncertainty for many other examples? | Condition a kernel on labelled rows. Repeatedly choose the largest sum of predicted variance reductions over other unselected pool rows. Update the covariance after each choice. |
| Coverage | Is a representative batch better than choosing the most distant points? | Greedily improve the best similarity available to each poorly covered neighbor. |
| Hybrid | Can disagreement improve coverage without spending the whole budget on outliers? | Weight variance reduction by the ranks of ensemble disagreement and neural–kernel disagreement. Reserve four of twenty places for uniform exploration. |

The covariance combines similarity of standardized PCA features, measured
response columns over visible rows and a gene-symbol prefix heuristic.
The last feature can help on familiar names and generalize poorly on unrelated
names. It is a spelling heuristic. For candidate j with conditional covariance C,
the gain is the sum of C[i,j] squared over remaining i other than j, divided by
C[j,j] + 0.5. This is an approximation to learning value. Its effectiveness must
be measured against random. The policy sees no development features or labels.

## Fidelity experiment

The reference reproduces Phase 2.5 selection within the initial 300 observations.
We compare its predictions with fixed neural/kernel mixtures, mixtures that
give the kernel more weight on familiar names, a conservative shrinkage toward
the observed mean, and corrections based on recurrent signed changes.
For the latter, bound the weight of unusually large changes relative to control
noise and scale the resulting profile to the observed mean norm. One version
applies the correction only where neural and kernel signs differ. Another
downweights residuals for readouts with poor signal relative to control variance.
The target's own prediction stays fixed across paired variants.

The active run chooses a variant on three folds of the initial 300 observations.
Use the same variant across policies for that start. A challenger must preserve
both fidelity proxies, improve at least one, keep PDS within 0.005 of the
reference and keep MAE within 0.5% of it. PDS and MAE must also meet the better
Mean/Ridge value for each metric. Among qualifying variants, maximize the sum
of the DES gain times two and the Pearson gain, breaking ties with PDS.
If none qualifies, keep the reference and record the fallback. These tolerances
are experimental choices. They are not organizer rules. Selection scores come
from reused development folds and are unsuitable as independent test estimates.

## Protocol and interpretation

- Use the same five partitions as Phase 2.5. Only train contributes labels to
  replay. Score all policies on the same development panel. Keep final reserved.
- Run four starts per line. The first two reproduce the earlier starting subsets.
  Each start includes five random seeds, the three new policies, uncertainty
  sampling and diversity sampling. Every replay acquires 20 distinct rows per
  round for 10 rounds, growing the labelled set from 300 to 500.
- Compute PDS, MAE, DES surrogate and delta Pearson surrogate for every round,
  including the reference predictor on the **same queried rows**, plus matched
  Mean and Ridge. Each curve has 11 points. Integrate rounds 1–10 only.
- Compare each policy against its own start's five-seed random mean. Report the
  mean and sample SD of paired differences and the number of starting subsets
  with an improvement. The starts share a development panel. Wins on this
  panel do not establish significance or official hidden-split performance.
- DES is direction agreement and delta Pearson is correlation over eligible
  coordinates, using the existing control-based FDR mask and 10-gene cutoff.
  Report the eligible count. No eligible rows means a missing score.
- After all replays finish, train the separate full-training-set comparison,
  select the correction on validation and score once on development. This
  comparison cannot influence any policy. The configuration and code hash
  are recorded in each line's manifest.

## Running and reading results

```powershell
python -B -m pytest -p no:cacheprovider -q tests
python -B scripts/phase26_jobs.py start
python -B scripts/phase26_jobs.py status
python -B scripts/phase26_jobs.py resume --run RUN_ID
```

Start launches two single-threaded CPU workers with a short stagger and an
available-memory check. Keep the host process running. Status reads saved
state only when invoked. Resume a stopped job using the same configuration,
code and data. The worker reconstructs previously revealed rows through the
oracle and continues at the next round. Notebook 09 uses the same worker and
runs the lines sequentially within one notebook session.

Under `outputs/phase26/<run>/<line>/`, open `summary.json` for the primary
policy and all paired AUC margins. Open `start_*/selection.json` for the
fidelity tradeoffs, each policy's JSON for its batch diagnostics and oracle audit,
and `supervised.json` for the separate prediction benchmark.
Use `virtualcell.phase26.fidelity.restore` with the original matching archive to
rebuild the selected predictor from a Phase 2.6 checkpoint.

