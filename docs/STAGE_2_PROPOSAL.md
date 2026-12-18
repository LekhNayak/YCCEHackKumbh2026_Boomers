# Stage 2 Implementation Proposal — Uncertainty and the Oracle Loop

**Proposal only. Nothing here is implemented.** Per the project rules, Stage 2 work does not
begin until Phase 1 is reviewed.

What makes this proposal worth reading is that Phase 1 measured two things that change the
obvious plan. Both are in `docs/DATASET_AUDIT_REPORT.md` and are restated here.

## 0. The two Phase 1 findings that constrain Stage 2

**(a) Per-target error is strongly predictable from effect size.** Validation PDS on the top
quartile of targets by effect magnitude is far above PDS on the near-null remainder. Because
~53% of K562 targets produce no measurable response, prediction error is mostly "is this
target null or not".

> **Consequence.** A deep ensemble's disagreement will largely rediscover effect size. That
> is *useful* for the Spearman(uncertainty, error) metric — it should score well almost for
> free — but it is **actively harmful** as an acquisition signal if it simply sends the
> budget to the loudest perturbations, which are also the ones the model already predicts
> best. This is precisely the mechanism by which "classic active-learning heuristics
> routinely lose to random gene selection", as the problem statement warns. Uncertainty
> sampling must be decomposed, not applied naively.

**(b) The model is under-dispersed and needs post-hoc calibration** (Phase 1 fits a scalar
dispersion factor on validation). Any ensemble variance will inherit that shrinkage bias, so
uncertainty must be calibrated against held-out error before it is trusted, not merely
computed.

## 1. Uncertainty estimator

**Start:** deep ensemble of **3** independently initialised GPC-RLR members (seeds
`20261218`, `7`, `101`), identical architecture, different init and batch order. Phase 1
trains one member in ~25 s on CPU, so 3 members is ~75 s and 5 members ~2 min — a 5-member
ensemble is affordable and should be evaluated once 3 works.

**Per-target uncertainty:**

```
u_epistemic(g) = mean_over_genes( std_over_members( pred_m(g) ) )
```

reported both as a per-target scalar (drives acquisition) and a per-gene vector (drives the
dashboard's uncertainty hotspots).

**Separating epistemic from irreducible noise.** This dataset supports the distinction
better than most, and we should use it: the 109 (K562) / 130 (RPE1) non-targeting replicate
rows give a direct per-gene estimate of measurement noise `sigma_noise(gene)`. Then

```
u_epistemic_adjusted(g) = mean_over_genes( max(0, std_members - sigma_noise) )
```

This is the single most valuable Stage 2 refinement available from the data we already have,
and it directly addresses the "epistemic versus irreducible" requirement.

**Calibration check (the 20-point rubric item):** Spearman rho between
`u_epistemic(g)` and the actual held-out `MAE(g)` / `1 - PDS(g)`, computed on the internal
test split. Must also be reported *stratified by effect size*, otherwise a high rho may only
mean "the ensemble found the null targets".

**Alternatives if the ensemble disappoints:** MC Dropout (free — dropout 0.2 is already in
the trunk; just keep it on at inference and sample 30 passes) as a cheap cross-check; a
per-gene heteroscedastic head predicting `log sigma` alongside the mean, trained with
Gaussian NLL, as the cheapest route to *aleatoric* uncertainty. A GP over the 141-dim frozen
feature space is tractable at n=1,439 and would give well-calibrated epistemic variance, but
it cannot share the low-rank output head, so it is a fallback rather than a plan.

## 2. Acquisition policy

Given finding (a), pure uncertainty sampling is the policy most likely to **lose to random**.
The proposed policy is explicitly a composite, with each term justified:

```
score(g) = u_epistemic_adjusted(g)
         - lambda_redundancy * max_{s in selected} prior_similarity(g, s)
         - lambda_crowding   * density_of_already_tested_neighbours(g)
```

selected greedily, batch size 20, so that within-batch diversity is enforced (a pure top-20
by uncertainty will pick 20 members of one co-regulated module and learn almost nothing new).

`prior_similarity` uses the frozen feature space Phase 1 already builds — plus GO/STRING
once the identifier mapping is cached.

**Policies to compare experimentally, not assume:**

| Policy | Why include |
|---|---|
| **Uniform Random** | Mandatory baseline 4, averaged over **5 seeds** as the rules require |
| Pure uncertainty (top-20) | The naive policy we predict will underperform; needed to show we tested it |
| Uncertainty + diversity | The proposal above |
| Core-set / k-center greedy in feature space | Pure diversity, no uncertainty — the control that isolates which term carries the gain |
| Expected model change | If affordable; low-rank head makes a cheap approximation plausible |

Phase 1's measured insight suggests the honest hypothesis is that **diversity, not
uncertainty, is the term that beats Random**, with uncertainty contributing mainly to the
calibration score. We should be prepared for that result rather than embarrassed by it.

## 3. Oracle loop

```python
select_batch(candidates, predictions, uncertainty, previously_tested_genes, batch_size=20)
```

Loop invariants to enforce in code, not by convention:

1. The Oracle holds the held-out labels behind an interface that **only** returns rows for
   genes already selected. The selection function must not receive the label matrix at all —
   enforce by passing the Oracle an index list and having it return rows, with the label
   array private to the Oracle object.
2. After each reveal, the newly-labelled targets join the training set and the model is
   retrained (not fine-tuned) from the same seed, so each round is reproducible in isolation.
3. The PCA basis and feature standardisation are **refitted on the growing labelled set each
   round**. Phase 1's features depend on training rows, so leaving the basis fixed from
   round 0 would be a subtle leak in the other direction (stale) and refitting it from all
   candidates would be a real leak. Refit from labelled data only.
4. Round metrics are appended to a per-round log before the next selection, so the learning
   curve cannot be retro-fitted.

**ALC-AUC:** area under the round-versus-error curve, rounds 1–10, against Uniform Random
averaged over 5 seeds. Our policy must beat it; the margin is 30 of 100 rubric points.

**A trap to avoid:** evaluating each round's error on the *remaining untested* pool makes the
curve depend on which genes were removed, so a policy that tests the hardest genes looks
worse. Evaluate on a **fixed held-out evaluation set disjoint from the acquisition pool**,
fixed before round 1.

## 4. Live-stage requirements

The rules require switching the Oracle to a freshly seeded blind split **or** to another
cell line, live. Phase 1 already supports both:

- `make_target_splits(..., seed=S)` reseeds the split; the Oracle is constructed from it.
- `--cell-line RPE1` runs the whole pipeline on the other cell line, and both are trained
  and validated in Phase 1. Note from the audit: the two cell lines share 99.9% of targets
  but only 84% of the measured gene panel, so the gene basis and gene-indexed features must
  be refitted per cell line — which the code already does.

Everything must be cached locally before the stage: both H5ADs, both checkpoints, and the
feature caches. No network call at demo time.

## 5. Dashboard (10 rubric points)

FastAPI + React + Plotly, serving precomputed JSON from the loop rather than training live:

- The 10-round error curve with Random (5-seed band) and Ridge-Linear references.
- Per-batch "why these 20": each gene's uncertainty, its redundancy penalty, and which
  already-selected gene drove that penalty.
- A predicted-versus-true delta view per target with the significant-gene set highlighted.
- Uncertainty hotspots as a gene x target heatmap.
- A cell-line / seed switch wired to the live-stage requirement.

## 6. Suggested order of work

1. 3-member ensemble; measure Spearman(uncertainty, error) **stratified by effect size**.
2. Noise-adjusted epistemic uncertainty using the control replicates.
3. Oracle interface with the leakage invariants above, plus a test that the selector cannot
   see unrevealed labels.
4. Uniform Random baseline, 5 seeds — *before* any clever policy, so the bar is fixed.
5. Core-set and uncertainty+diversity policies; compare honestly.
6. Dashboard on the frozen round logs.
7. `EVAL_REPORT.md` filled from measured numbers only.
