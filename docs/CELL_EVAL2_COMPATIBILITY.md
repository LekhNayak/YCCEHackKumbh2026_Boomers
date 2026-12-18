# cell-eval2 Compatibility and Metric Provenance

**Stage 1 update.** We ran the installed cell-eval2 0.22.0 bulk PDS and MAE
functions directly on the supplied shifts. We also ran its overlap function on
locally derived ranks. Only the DE inputs remain approximate. See
[the measured results](../EVAL_REPORT.md) and [the reproduction guide](STAGE1.md).

## 1. Evaluator facts established

Verified against the ArcInstitute/cell-eval2 repository documentation:

| Item | Value |
|---|---|
| Package | `cell-eval2` |
| Version at time of writing | 0.22.0 |
| Python requirement | `>=3.11` |
| Install | `pip install cell-eval2` |
| CPU-capable | Yes (`[gpu]`, `[gpudge]`, `[scale]` are optional extras) |
| Core deps | anndata>=0.10, numpy>=1.26, polars>=1.0, scanpy>=1.10, scipy>=1.11, pyyaml |
| Python API | `compute_metrics`, `aggregate_metrics`, `EvalConfig`, `DEParams`, `compute_ceiling` |
| CLI | `cell-eval2 run / baseline / score / prep-cache` |
| Presets | `vcc2026`, `v1`, `v2`, `cell-eval-0.7.6` |

## 2. The blocking incompatibility

The end-to-end Wilcoxon workflow expects **per-cell AnnData** — a cells x genes matrix of raw counts
(`input_type="counts"`) or log-normalized expression (`input_type="lognorm"`), with a
perturbation label per cell in `obs`. It computes pseudobulk *internally*, subtracts the
control pseudobulk *internally*, and runs a per-perturbation **Wilcoxon** test across cells to
call differentially expressed genes.

The two MED-01 development files are none of those things. From our audit:

- One row per **perturbation**, not per cell (2,285 rows in K562, 2,679 in RPE1).
- `.X` is already a **z-normalized relative expression shift against non-targeting
  controls** — i.e. it is already the effect vector `delta`, centred near zero, with
  negative values. It is not counts and not lognorm.
- There are **no single cells and no per-cell variance** in the file, so no Wilcoxon test
  can be run.

Consequences, metric by metric:

| Metric | Runnable on these files? | What we do |
|---|---|---|
| `pds_cosine`, `pds_l2`, `pds_l1` | **Yes** | Native PDS functions plus a local parity check — see §3 |
| `expr_mae` / MAE | **Yes** | Native mean absolute error on effect vectors |
| `delta_pearson_degs` | **No** — needs a Wilcoxon DEG call | Empirical-null surrogate, §4 |
| `de_wilcoxon_*` family | **No** — needs single cells | Not reported |
| DES | **Approximate DE input only** | Native overlap function with local significant sets, section 5 |

### Bulk PDS inputs

cell-eval2 defines the effect as `delta_p = pseudobulk(p) - pseudobulk(control)` and then
computes PDS from distances between those effect vectors. The supplied files hand us
`delta_p` directly, already produced by that same subtraction in the authors' own pipeline.
Our PDS therefore operates on exactly the quantity cell-eval2 would have arrived at. The
only difference is that the subtraction happened upstream. Re-deriving a delta from a delta
would double-normalize and is explicitly avoided (`configs/dataset_v1.yaml:
recompute_delta: false`).

## 3. PDS, as implemented

Stage 1 runs `cell_eval2.metrics.discrimination.discrimination_score`. The earlier local implementation in `src/virtualcell/metrics.py` matches the
documented cell-eval2 formula:

```
rank_p = |{q : d(δ̂_p, δ_q) < d(δ̂_p, δ_p)}| + (|{q : d = d(δ̂_p, δ_p)}| - 1) / 2
PDS_p  = 1 - rank_p / (P - 1)
```

- Distance: **cosine** by default (`d_cos = 1 - a·b / (‖a‖‖b‖)`), which is the v2 default.
  Stage 1 also reports L1. Earlier phase reports included L2.
- Mid-ranks are used for ties, as specified.
- Denominator `P - 1` is the v2 `rank_denominator = "n-1"` convention.
- **The target gene is excluded by default**, as cell-eval2's `pds_*` metrics do.
- Range `[0, 1]`, higher is better, **0.5 is chance**.

The target-gene exclusion is not a detail. Our audit found that a CRISPRi knockdown drops the
target's own transcript in 90.9% of K562 targets (median effect -0.71 against ~0.00 for a
random gene). Without exclusion, a model that predicts *nothing but* that dip scores above
0.9 PDS while being biologically useless. With exclusion it scores at chance. We verified
both numbers as a regression test (`tests/test_metrics.py::test_pds_excludes_target_gene`),
and every PDS figure we report is the excluded, non-gameable version.

## 4. `delta_pearson_degs` — documented surrogate

cell-eval2 calls DEGs with a per-perturbation Wilcoxon test over cells, BH-adjusted, at
`p_adj_threshold = 0.05`. We cannot run it: there are no cells.

**Our substitute, and why it is defensible:** the files contain 109 (K562) and 130 (RPE1)
independent *non-targeting* pseudobulk replicate rows. These went through the identical
normalization pipeline as the perturbation rows, so they provide a genuine per-gene null
distribution for exactly the quantity being tested. We therefore:

1. Compute `z = (delta - mean(control_rows)) / sd(control_rows)` per gene.
2. Convert to two-sided p-values and apply Benjamini-Hochberg at FDR <= 0.05.
3. Correlate predicted against true effect over each target's significant genes, excluding
   the target gene, scoring NaN for targets with fewer than 10 significant genes — matching
   cell-eval2's own gating and its -1 charge for a constant prediction.

This is a **z-test against an empirical replicate null, not cell-eval2's Wilcoxon**. The
numbers are internally consistent and reproducible but are not interchangeable with an
official leaderboard figure. Labelled `delta_pearson_degs (surrogate null)` everywhere.

## 5. Differential Expression Score

[Arc defines DES as recovery of the differential gene set](https://github.com/ArcInstitute/arc-virtual-cell-atlas/blob/main/virtual-cell-challenge/README.md).
The [cell-eval2 metric reference](https://github.com/ArcInstitute/cell-eval2/blob/main/docs/metrics.md)
lists `de_wilcoxon_overlap` in the three-metric VCC profile with L1 PDS and MAE.
The MED-01 excerpt does not identify an exact preset. The Phase 2.7 report gives
both L1 and cosine PDS and keeps overlap separate from direction.

For these archives, `phase27/evaluator.py` derives significant sets separately for
real and predicted responses using the control null from section 4. Each list is
ordered by absolute signed shift. For N reference calls, native `de_overlap(k=None)`
counts shared entries among the first N predictions and divides by N. Either
list being empty gives zero. The code passes ranked lists to PreparedDE and
checks the native result per target against an independent set calculation.

- `des_overlap_proxy` keeps the self-coordinate as in the overlap metric.
- `des_offtarget_proxy` excludes the target's own entry from both ranked lists.
- `direction_at_de_proxy` is the old `des_surrogate`, sign agreement on the real
  off-target set with at least ten entries. Never substitute it for overlap.

The supplied files have neither paired Wilcoxon tables nor per-cell observations.
Control-based calls and absolute shift ranks are a documented approximation.
With actual matched tables, `scripts/score_stage1_de.py` accepts CSV or Parquet
inputs and evaluates overlap from adjusted p-values and log fold changes.

## 6. Why we do not use the `vcc2026` preset

As the problem statement instructs, we do not assume `vcc2026` is the MED-01 configuration.
It is a six-member rescaled composite (`pds_cosine`, `expr_mse_unbiased_capped_norm`, and
four `de_wilcoxon_*` members) built for the Arc Virtual Cell Challenge, where 0 is the
mean-response baseline and 1 is a replicate measurement. Four of its six members need
single cells. MED-01 names its own metric set and its own four baselines, and that list is
what we score against.

## 7. Full cell-level evaluation

If single-cell or raw-count data becomes available (the hidden ground-truth split, or the
full Replogle single-cell release), the evaluator runs unchanged:

```bash
pip install cell-eval2 pdex
cell-eval2 run -ap pred.h5ad -ar real.h5ad \
  --pert-col target_gene --control non-targeting \
  --input-type counts --profile de -o outputs/cell_eval2/
```

`pred.h5ad` must carry the same cells and genes as the reference. Our predictor emits
per-target effect vectors, so producing that file additionally requires a control profile to
add the effect back onto — which the pseudobulk development files do not contain in
absolute-expression form. This is recorded as a known limitation, not a solved problem.

## 8. Reproducing our metric figures

```bash
python tests/test_metrics.py          # 5 self-checks on PDS, BH-FDR, gating, split hygiene
python scripts/run_phase1.py --cell-line K562 --also-audit-other
```
