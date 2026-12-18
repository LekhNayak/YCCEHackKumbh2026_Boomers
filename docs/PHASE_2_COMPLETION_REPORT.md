# Phase 2 Completion Report — Uncertainty and Active Learning

**Track:** HackKumbh 2026 MED-01 · **Team:** Team Boomers
**Scope:** items 7–17. The biologist triage dashboard is **not** started, as instructed.
> **Archived preliminary run.** The pool included validation targets.
> See [Phase 2.5](PHASE_2_5.md) for the corrected protocol. Exclude the numbers
> below from final performance claims.

Every number was measured on this machine. The results that contradict our own Phase 1
predictions are reported as such.

> **Headline, stated honestly up front.** The Stage 2 requirement — beat Uniform Random
> Acquisition on ALC-AUC — **is met, and the winning policy replicates.** The combined
> uncertainty-plus-redundancy policy beats Random by more than the random-seed spread at
> **both** K562 split seeds (+0.0083 and +0.0136). Pure uncertainty and pure diversity each
> **flip sign** between splits, so their single-run results are noise.
>
> The margins are small (0.5–2.3% relative) and the RPE1 result sits inside the noise, so
> this is a replicated but modest gain, not a solved problem.
>
> **Uncertainty calibration is the weak deliverable.** ρ(uncertainty, error) is +0.15 on
> K562 and +0.36 on RPE1, and much of that is effect-size re-discovery: within the top
> effect-size tercile the correlation is ≈ 0 on both cell lines. The measured cause is that
> ensemble disagreement runs 4–8× *below* the assay's own noise floor.

---

## 1. Item-by-item status

| # | Requirement | Status |
|---|---|---|
| 7 | Three-member deep ensemble, identical training targets, independent init seeds | **done** — `model_seeds=(20261218, 7, 101)`, identical `train` partition, enabled by the item-3 seed separation |
| 8 | Per-target uncertainty, calibrated on a separate partition | **done** — the `calib` partition (206 K562 / 239 RPE1 targets), disjoint from train, val, dev and final |
| 9 | Spearman between uncertainty and held-out error | **done, result is weak** — see §3 |
| 10 | Simulated oracle over archived labels only | **done** — `oracle.VirtualOracle`, guarantees enforced in code (§4) |
| 11 | 10 rounds × 20 distinct labels = 200, no duplicates or unauthorised access | **done and audited** — all 16 policy runs pass `assert_protocol_satisfied()` |
| 12 | Uniform Random over five seeds | **done** — seeds 0–4, run *before* any other policy |
| 13 | Uncertainty vs diversity vs combined | **done** — §5; the winner is inconsistent across cell lines |
| 14 | ALC-AUC on a fixed evaluation set disjoint from the pool | **done** — evaluation set drawn from `calib`, never acquired from |
| 15 | Notebooks 05–07 | **done** — generated and `nbformat`-validated; **not executed on Kaggle** |
| 16 | Save all measured results, curves, diagnostics, logs, metadata | **done** — §7 |
| 17 | This report | **done** |

---

## 2. Protocol

Fixed before any policy ran, so no policy could be tuned against the measurement.

| Element | K562 | RPE1 |
|---|---|---|
| Initial labelled seed | 300 targets | 300 targets |
| Candidate pool (from `train` + `val`) | 935 | 1,136 |
| Fixed evaluation set (from `calib`) | 206 | 239 |
| Rounds × batch | 10 × 20 = 200 labels | 10 × 20 = 200 labels |
| Ensemble per fit | 3 members, seeds (20261218, 7, 101) | same |
| Epoch budget inside the loop | 40, fixed, no early stopping | same |
| `final` partition | **never read** | **never read** |

Two choices worth defending:

**The basis is refitted on the labelled set every round.** The PCA basis is derived from
training rows, so freezing round 0's basis goes stale as data arrives, while fitting it over
the whole candidate pool would leak unlabelled structure. Refitting on labelled data only is
the one option that is neither stale nor leaky.

**Every policy uses an identical fixed epoch budget with no early stopping.** Early stopping
would let training luck differ between policies; with a fixed budget, differences in the
learning curve reflect *which labels were acquired*, which is the thing being measured.

---

## 3. Uncertainty estimation and calibration (items 7–9)

### The measured calibration

Spearman ρ between per-target uncertainty and held-out error on `calib`:

| | K562 | RPE1 |
|---|---|---|
| ρ(uncertainty, MAE) — ensemble raw | **+0.1536** | **+0.3566** |
| ρ(uncertainty, 1 − PDS) | +0.0637 | **−0.2371** |
| ρ(uncertainty, effect size) | +0.1171 | +0.2796 |
| Within effect-size tercile 1 / 2 / 3 (vs MAE) | +0.273 / −0.008 / +0.092 | +0.529 / +0.100 / +0.001 |

**Read the stratified row, not the headline.** Phase 1 established that per-target error
tracks effect size, so an unstratified ρ can look healthy while the ensemble has only
learned to flag the null targets. That is largely what happened: on both cell lines nearly
all the signal sits in the *lowest* effect tercile and collapses to roughly zero in the
highest. On RPE1 the correlation with `1 − PDS` is actually **negative**, meaning the
uncertainty is anti-informative about discrimination error.

### Why it is weak — the diagnosis

The decisive measurement:

| | K562 | RPE1 |
|---|---|---|
| Mean across-member SD (init-only ensemble) | **0.0128** | **0.0284** |
| Mean control-replicate noise floor | **0.1044** | **0.1217** |
| Ratio | **1 : 8.2** | **1 : 4.3** |

**Ensemble disagreement is 4–8× smaller than the assay's own measurement noise.** A small,
heavily regularised, residual-on-mean model with zero-initialised heads converges to nearly
the same solution from any initialisation, so init-only disagreement carries little
information about error.

This also explains a counter-intuitive result: **subtracting the noise floor makes
calibration worse, not better** (K562 ρ falls from +0.154 to +0.089). Because the floor
exceeds the disagreement for almost every gene, `max(0, sd − floor)` clips nearly everything
to zero and discards the ranking. We therefore report the *raw* disagreement as primary and
keep the noise-adjusted variant only as a documented negative result.

Two diagnostics confirm the mechanism (both deliberately outside item 7's specification,
which fixes the training targets):

| Variant | K562 member SD | K562 ρ(MAE) | RPE1 ρ(MAE) |
|---|---|---|---|
| init-only (**the reported one**) | 0.0128 | +0.154 | +0.357 |
| bagged (80% subsets) | 0.0186 (+45%) | **+0.196** | **+0.403** |
| MC dropout (30 passes) | 0.0112 | +0.084 | +0.370 |

Bagging raises both member diversity and calibration on both cell lines, confirming the
hypothesis. **Item 7 specifies identical training targets, so we did not substitute it** —
but the evidence says a bagged or otherwise data-diversified ensemble is the right change.

### Alternative estimators

`scripts/compare_uncertainty.py` scores five estimators on the same ensemble and partition:

| Estimator | K562 ρ(MAE) | K562 ρ(effect) | RPE1 ρ(MAE) | RPE1 ρ(effect) |
|---|---|---|---|---|
| ensemble_raw | +0.154 | +0.117 | +0.357 | +0.280 |
| ensemble_noise_adjusted | +0.089 | +0.051 | +0.342 | +0.257 |
| ensemble_snr | +0.153 | +0.117 | **+0.357** | +0.279 |
| feature_distance_k10 | **+0.220** | +0.215 | +0.093 | +0.059 |
| feature_distance_k1 | +0.175 | +0.145 | +0.112 | +0.029 |

**No estimator is reliably best.** Distance-to-labelled-set wins on K562 (+0.220) and loses
badly on RPE1 (+0.093); the ensemble wins on RPE1 (+0.357) and is middling on K562. Worse,
`feature_distance_k10`'s K562 advantage comes almost entirely from effect-size correlation
(ρ(effect) = +0.215, within-stratum terciles +0.196/−0.047/+0.034), so it is not obviously
measuring epistemic uncertainty at all.

### Does the ensemble predict better than one member?

| Calib PDS | single member | ensemble mean |
|---|---|---|
| K562 | 0.5813 | **0.5891** |
| RPE1 | **0.5342** | 0.5312 |

Averaging helps K562 and very slightly *hurts* RPE1 — consistent with members that barely
disagree.

---

## 4. The simulated oracle (items 10–11)

`src/virtualcell/oracle.py` reveals rows of the archived, already-published Replogle matrix.
No experiment is performed or proposed; "querying the oracle" means reading a row of a file
that has been on figshare since 2022.

The leakage rules are enforced in code, not left to the caller:

| Guarantee | Mechanism |
|---|---|
| The label matrix is never handed out | private name-mangled attribute; `test_oracle_does_not_expose_the_label_matrix` scans every public attribute |
| Only pool members can be queried | membership check against the declared candidate pool |
| No target twice | revealed-set check across rounds |
| Exactly 20 distinct per round | size and duplicate checks |
| Hard round and total budgets | counters, not conventions |
| A refused call reveals nothing | every check runs before any state mutates |

A policy receives candidate **indices**, predictions and uncertainties — never a label. This
is what the rules demand: *"do not simulate Oracle access by secretly reading all held-out
labels before selection."*

**Audit result: all 16 policy runs (8 per cell line) pass `assert_protocol_satisfied()`** —
10 rounds completed, 200 labels revealed, 200 distinct, all within pool, budget respected.
Verified independently by re-reading the saved JSON (§7).

`tests/test_phase2.py` carries 15 checks, 7 of them attempted violations that must be
refused.

---

## 5. Acquisition benchmark (items 12–14)

ALC-AUC is the trapezoidal area under the round-versus-PDS curve on the fixed evaluation
set, normalised by rounds. Higher is better.

### K562 — evaluation set 206 targets

| Policy | ALC-AUC (PDS) | vs random | Final-round PDS | Beats random? | Exceeds seed spread? |
|---|---|---|---|---|---|
| **Uniform Random (×5 seeds)** | 0.5816 | — | 0.5859 | — | — |
| uncertainty | 0.5850 | +0.0034 | 0.5986 | yes | **no** |
| diversity | 0.5798 | **−0.0018** | 0.5798 | **no** | no |
| **combined** | **0.5899** | **+0.0083** | **0.6097** | yes | **yes** |

Random-seed spread (sd over 5 seeds): **0.0076**.

### RPE1 — evaluation set 239 targets

| Policy | ALC-AUC (PDS) | vs random | Final-round PDS | Beats random? | Exceeds seed spread? |
|---|---|---|---|---|---|
| **Uniform Random (×5 seeds)** | 0.5135 | — | 0.5154 | — | — |
| uncertainty | 0.5160 | +0.0025 | 0.5278 | yes | yes |
| **diversity** | **0.5166** | **+0.0031** | 0.5249 | yes | yes |
| combined | 0.5148 | +0.0013 | 0.5207 | yes | **no** |

Random-seed spread (sd over 5 seeds): **0.0017**.

### What this actually shows

**The requirement is met**: on each cell line at least one policy beats Uniform Random by
more than the random-seed spread. But three caveats are load-bearing:

1. **At a single split the winner looks inconsistent** — `combined` wins K562 while
   `diversity` loses there, and `diversity` wins RPE1 while `combined` sits in the noise.
   §6 resolves this with a second K562 split: `combined` replicates and the other two flip
   sign. Read §6 before drawing conclusions from this table.
2. **The margins are small.** +0.003 to +0.008 ALC-AUC against a baseline of 0.51–0.58 is a
   0.5–1.5% relative improvement. Over 200 acquisitions that is real but modest.
3. **One sample per policy against five for random.** The policies are deterministic given
   fixed model seeds, so each contributes a single draw. Comparing one draw against a
   mean ± sd is weaker evidence than the table's tidy appearance suggests. §6 tests this.

### Our Phase 1 prediction was wrong

`docs/STAGE_2_PROPOSAL.md` §2 predicted, from the measured link between error and effect
size, that *"diversity, not uncertainty, is the term that beats Random."* That was wrong in
a specific and instructive way: pure diversity turns out to be the *least stable* policy,
reversing sign between two splits of the same cell line (−0.0018 then +0.0110). The term
that actually replicates is uncertainty **combined with** a redundancy penalty. We are
recording the miss rather than quietly re-describing it.

---

## 6. Robustness check at a second split seed

Because each policy contributes one draw, we re-ran the whole K562 benchmark at
`--split-seed 777` — a different partition of the same data — with three random seeds.
Results in `outputs/phase2/K562_seed777/`; all 6 runs pass the oracle protocol audit.

| Policy | ALC-AUC | vs random | Beats random? | Exceeds spread? |
|---|---|---|---|---|
| **Uniform Random (×3 seeds)** | 0.5906 | — | — | — |
| uncertainty | 0.5885 | **−0.0021** | **no** | no |
| diversity | 0.6017 | +0.0110 | yes | yes |
| **combined** | **0.6042** | **+0.0136** | yes | **yes** |

Random-seed spread at this split: 0.0063.

### This is the most informative table in the report

Comparing the three configurations we measured:

| Policy | K562 seed 20261218 | K562 seed 777 | RPE1 seed 20261218 | Replicates? |
|---|---|---|---|---|
| uncertainty | +0.0034 (below spread) | **−0.0021** | +0.0025 | **no — flips sign** |
| diversity | **−0.0018** | +0.0110 | +0.0031 | **no — flips sign** |
| **combined** | **+0.0083** ✓ | **+0.0136** ✓ | +0.0013 (below spread) | **yes on K562, both seeds** |

**Only `combined` beats Uniform Random by more than the seed spread at both K562 split
seeds.** `uncertainty` and `diversity` each reverse sign between the two splits — which means
their single-split results in §5 were noise, and that a team reporting either one from a
single run would be reporting an artefact.

This also revises §5's reading of our failed Phase 1 prediction. Diversity did not simply
"lose"; it is *unstable*, scoring −0.0018 at one split and +0.0110 at another. The stable
finding is that **uncertainty alone is not enough and diversity alone is not reliable, but
uncertainty with a redundancy penalty replicates.** That is consistent with the problem
statement's warning that classic heuristics lose to random, and it is the one Stage 2
conclusion we would defend.

---

## 7. Saved artefacts (item 16)

```
outputs/phase15/<cell_line>/
├── audit.json, splits_v2.json, metrics.json
├── feature_space_v2.npz, predictions_dev.npz
└── gpc_pds.pt, gpc_loss.pt
outputs/phase2/<cell_line>/
├── uncertainty_calibration.json      # ensemble + diagnostics + stratified rho
├── uncertainty_estimator_comparison.json
├── uncertainty_calib.npz, uncertainty_estimators.npz
└── active_learning.json              # per-round logs, curves, ALC-AUC, oracle audits
outputs/phase2/K562_seed777/          # the robustness run, tagged so nothing is overwritten
```

`active_learning.json` holds, for every run: the policy, rng seed, the full 11-point PDS and
MAE curves, ALC-AUC, the oracle audit, and per round the selected indices, the selected gene
symbols, the mean uncertainty of the selected batch against the pool mean, and the
evaluation scores. That is enough to reconstruct every curve and to explain every batch —
which is what the dashboard will need.

Reproducibility metadata on every file: dataset fingerprint, `split_seed`, `model_seed`s,
partition sizes, protocol parameters, environment and device.

---

## 8. Limitations and what remains

1. **Uncertainty calibration is the weakest deliverable.** ρ ≈ +0.15 (K562) is not a usable
   signal. The diagnosed cause — disagreement 4–8× below the noise floor — points at a
   concrete fix (data-diversified members), which measurably helped in diagnostics but was
   outside item 7's specification.
2. **Much of the remaining correlation is effect-size re-discovery.** Within the top
   effect-size tercile the correlation is ~0 on both cell lines. An acquisition policy that
   leans on this will chase loud perturbations, which is the documented way to lose to
   random.
3. **No consistent best uncertainty estimator across the two cell lines** — the ensemble
   wins on RPE1, distance-to-labelled-set on K562, and they rank oppositely. Since the live
   stage allows switching cell lines, this matters.
4. **The policy replication covers K562 only.** §6 used two split seeds on K562; RPE1 was run
   at one split, where `combined` sits inside the noise. RPE1 needs the same two-split
   treatment before we would claim the policy transfers.
5. **RPE1's Stage 1 MAE gate is still failed** (Phase 1.5 item 4) and that is upstream of
   everything here.
6. **Notebooks 05–07 have not been executed on Kaggle.** They are `nbformat`-valid and run
   the same code path locally.
7. **`final` has still never been read.** It remains available for exactly one scoring pass.

### Recommended next steps, in order

1. Replace the init-only ensemble with a **data-diversified** one (bagging measurably
   improved calibration on both cell lines) — the single highest-value change.
2. Run **several seeds per policy** so the ALC-AUC comparison rests on distributions.
3. Investigate why `feature_distance` and `ensemble` uncertainty rank oppositely on the two
   cell lines before committing to either in the dashboard.
4. Fix RPE1's Stage 1 MAE gate.
5. Only then build the dashboard, on the frozen round logs that already exist.

---

## Reproduce

```bash
python tests/test_metrics.py          # 9 checks
python tests/test_phase2.py           # 15 checks, 7 attempted oracle violations
python scripts/run_phase15.py --cell-line K562
python scripts/run_phase2.py  --cell-line K562          # ~30 min, 264 model fits
python scripts/compare_uncertainty.py --cell-line K562
```

`--quick` gives a 3-round smoke test in about three minutes. Nothing here reads the `final`
partition; `run_phase15.py --score-final` is the only route to it.
