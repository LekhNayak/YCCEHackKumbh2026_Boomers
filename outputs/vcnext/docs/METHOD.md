# Method — the paired screen as the prior

## 1. The problem this is answering

Two facts about MED-01 are established and uncomfortable.

**Capacity is not the constraint.** Ahlmann-Eltze, Huber & Anders (*Nature Methods*
22(8):1657–1661, 2025) report that deep perturbation models do not yet beat simple linear
baselines on exactly these Replogle datasets, and PertEval-scFM (bioRxiv
2024.10.02.616248) finds frozen single-cell-foundation-model embeddings do not
consistently beat simple baselines under distribution shift. Two independent pipelines on
this problem land at Ridge PDS 0.5734 and 0.5753 on K562. A bigger network is not the
lever.

**Active learning at this budget is supposed to fail.** Hacohen, Dekel & Weinshall
(*Active Learning on a Budget: Opposite Strategies Suit High and Low Budgets*, ICML 2022,
PMLR v162:8175–8195) prove a phase transition: at low budget, querying *typical* examples
wins and querying *uncertain* examples loses, and the order reverses only once the budget
is large. IterPert (Huang et al., bioRxiv 2023.12.12.571389) places Perturb-seq design
inside that regime and concludes that *prior knowledge* — not a cleverer acquisition
function — is what makes budgeted active learning work, reporting better than a 3× speedup
over the best baseline strategy from multi-modal priors.

200 acquisitions from a ~630-row candidate pool is low budget. So the question is not
"which acquisition heuristic?" but "**what is the best prior available?**"

## 2. The prior: a measured response, not an annotation

Some of this literature describes a gene from the outside. GraphReach (arXiv:2503.14571)
frames selection as greedy maximum coverage of 1-hop neighbourhoods on a Gene-Ontology
Jaccard graph. GeneDisco (arXiv:2104.02822) benchmarks over the same family of inputs.

**IterPert does not, and an earlier draft of this document said it did.** That claim was
wrong and is withdrawn. IterPert uses six prior modalities, and the first is *"Additional
Perturb-seq data … mean pseudo-bulk expression change"* against non-targeting controls from
another cell context — a measured cross-context response, not an annotation. Its optical
pooled screen prior is a measured response too. Only its PPI and literature priors are
annotations, and they are the ones its own ablation ranks lowest.

So the raw material this entry uses — **a measured, transcriptome-wide response to knocking
the same gene down in another cell line** — is prior art on *both* halves of the task, not
just the prediction half. Luan et al. (below) for prediction, IterPert for acquisition.

**Prior art, stated plainly.** Using a same-target response from another cell background as
the transfer source is *not* new, and an earlier draft of this document wrongly claimed it
was. Luan, Chen, Yu & Yang (*Centered cross-context perturbation transfer on the public
2025 Virtual Cell Challenge benchmark*, bioRxiv 10.64898/2026.10.20.760514v1, October 2026)
build their method on exactly that: "external same-target responses" from KOLF2.1J iPSC
transferred to H1 hESC, with Replogle K562 and RPE1 among their inputs, explicitly without
annotation graphs or language-model embeddings. They report DES 0.3718 / PDS 0.8614 on the
public VCC TEST100. That is the same idea as this entry's Stage 1, arrived at
independently, and this document cites them for the centering coefficient regardless. The
honest position is **convergent, not novel**. (Their selected centering coefficient is
1.25; the gated grid here selected 1.25 independently on its own validation split, from a
ten-point grid that contains it — convergence worth noting, not a result.)

Relatedly, the AdaPert benchmark (arXiv:2602.18885) reports a *Perturb Mean* baseline —
the same perturbation averaged over other cell lines — at Discrim-L1 **0.9086** on its
cross-cell-line K562 split, ahead of every deep model it tests. Different split and
different scoring from this entry, so the number is not comparable, but the direction is
the same and it is further evidence the idea is in the air.

**What this entry can defend is not the prior but the FORM in which it is used — and the
difference is measured, not argued.** IterPert turns each candidate's cross-context response
vector into a *similarity kernel*, fuses it with the model kernel by a mean, and then selects
by greedy max-min *diversity* in that fused space. This entry instead reduces the same
cross-context response to a per-candidate *scalar magnitude* and selects by rank. Both rules
were run here, on the same prior, the same pool and the same budget:

| rule applied to the same paired screen | K562 Δ ALC-AUC | RPE1 Δ | clears random |
|---|---|---|---|
| rank by donor response strength (this entry) | **+0.01024** | **+0.01054** | 3/3, 3/3 |
| diversity in donor-kernel space (`donor_typiclust`, IterPert's form) | +0.00149 | +0.00319 | 1/3, 1/3 |

A factor of about seven, and only one of the two clears uniform random reliably. Two further
differences bear on why. First, **budget**: IterPert's benchmark is 100 perturbations per
round over 5 rounds on a pool of roughly 1,750; this task is 20 per round over 10 rounds on
roughly 630. Diversity-style selection is exactly what the budget-transition result predicts
should weaken as the batch shrinks, and the measurements above are consistent with that.
Second, **what the prior is asked to do**: here the paired screen is a *non-response
predictor* — donor effect size predicts at AUC 0.826 which recipient perturbations will clear
the control noise floor, before any label is bought — rather than a geometry in which to
spread out.

Two supporting controls, both of which could have gone the other way: the donor-free arm
(EVAL_REPORT §2.7), showing effect-size-weighted acquisition yields nothing without the
paired screen; and the three-way decomposition (§2.8), showing **85–88% of the acquisition
gain survives removing the paired screen from the *predictor*** — so the gain is attributable
to the policy, not to a better model being queried.

The pairing is not marginal:

| | K562 | RPE1 |
|---|---|---|
| Targets | 2,057 | 2,393 |
| Also screened in the other line | **2,055 (99.9%)** | 2,055 (85.9%) |
| Shared measured panel | 7,226 genes (84.4% of panel) | 7,226 (82.6%) |

And it is informative without being redundant. Over the 2,055 paired targets, the cosine
between a gene's K562 and RPE1 response on the shared panel (own transcript masked) is
**0.180**, against **0.052** for the same genes paired at random. Restricted to pairs where
both lines clear their own control noise floor it is **0.291 against 0.083**.

That ratio is the whole design brief. A cosine of 0.18–0.29 is far too low to copy the
donor response across — but PDS is a *ranking* metric, and 0.18-against-0.05 is a very
large discriminative margin. The paired screen does not tell you what the response is. It
tells you which response is this gene's.

This is also precisely what the Virtual Cell Challenge 2026 organisers reported as the
state of the art's shape: leading methods mainly recovered perturbation effects **shared
across cell lines**, while cell-line-specific responses stayed hard. A statement that the
shared component is large is a statement that a paired screen is worth a lot.

## 3. Stage 1 — transfer, calibrate, then fit the remainder

```
pred(q) = mean_observed
        + c · beta ⊙ (donor_aligned(q) − donor_aligned_mean)     # shared component
        + kernel_ridge( residual after that term )(q)             # context-specific
pred[q, own transcript] = median observed self-knockdown dip
```

**Align.** The donor response is placed in recipient panel coordinates by Ensembl ID
(never by symbol — zero of 2,285 raw perturbation labels match a measured `gene_name`
string), zero where the gene is off the shared panel or the target was never screened in
the donor line. Each target's own transcript is zeroed on both sides, because PDS excludes
it and leaving it in lets the self-knockdown dip masquerade as signal.

**Calibrate.** The donor's responses are on the donor's own z-scale: feeding them in raw
inflates predicted magnitude and destroys MAE even while PDS improves. So for each readout
gene *j*, the recipient's observed deviation is regressed on the donor's aligned value at
the same gene, ridge-shrunk, fitted on observed recipient rows only. A gene the donor does
not predict gets beta ≈ 0 rather than noise. This is the *transfer → calibrate* step the
2026 Virtual Cell Challenge entries converged on, done per gene.

**Fit the remainder.** Kernel ridge over a three-block composite kernel — recipient
readout-column similarity, cross-line donor response similarity, and (ablatable, reported
with its weight) a gene-symbol prefix prior. The donor block is gated to zero wherever
either side is a transfer orphan, which is what makes the model *degrade* to the
single-line model instead of breaking. A test asserts that reduction exactly.

**The centering coefficient `c`** is the scalar from bioRxiv 10.64898/2026.10.20.760514v1,
swept on validation, never assumed. It is selected under two explicit gates: the
configuration must beat Perturbation-Mean on **both** MAE and the DES surrogate, and must
sit within 0.5% of the best MAE anywhere in the grid. Without the second gate the argmax
walks up the centering axis and buys PDS with response scaling — the exact failure mode
that paper warns about. The ungated argmax is recorded next to the gated pick so the size
of the gap the gate closes is visible instead of hidden.

## 4. Stage 2 — spend the budget where a label can be read

The research diagnosis of why nothing beats random on K562: **53.5% of K562 targets never
move above the control noise floor** (34.4% on RPE1). About half of every random batch
therefore buys a row carrying no measurable signal, which compresses the margin between
*any* policy and random until nothing clears the band. Robinson, Tax, Mudd & Guy (2024)
give the correction — weight acquisition by the probability of observing a usable label,
via an upper confidence bound on the expected utility — but it needs a predictor of that
probability which does not read the label.

**The donor screen is that predictor.** Measured:

| | K562 | RPE1 |
|---|---|---|
| Spearman, donor effect size vs recipient effect size | +0.632 | +0.634 |
| AUC, donor effect size predicts recipient measurability | **0.826** | **0.802** |
| Measurable fraction, random batch | 0.465 | 0.665 |
| Measurable fraction, top 200 by donor effect size | **0.870** | **0.975** |
| Measurable fraction, bottom 200 | 0.095 | 0.285 |

So:

```
score(g) = P_ucb(g is measurable) · marginal coverage gain(g)
```

`P_ucb` is a logistic fit of revealed measurability on donor effect size, refitted each
round from revealed rows only, taken at its upper confidence bound so a thinly-sampled
strength band is not permanently written off. The information term is **coverage, not
uncertainty**, because uncertainty is measured to be *anti*-correlated with error on this
dataset — twice, independently (`distance` rho −0.227 in the peer project, −0.258 from an
independent Bayesian-ridge ensemble, and −0.101/−0.223 here). Four of every twenty places
are reserved for uniform exploration, so the policy cannot collapse onto one strength band
and the measurability model keeps seeing counter-examples.

The comparison set is built to be falsifiable, not to flatter:

| Policy | Why it is in the list |
|---|---|
| `random` | mandatory baseline; the band every margin is measured against |
| `uncertainty` | mandatory contrast. **Genuine GP posterior variance**, not a magnitude proxy — a magnitude proxy would make it a disguised effect-size policy and the headline comparison a tautology |
| `magnitude` | ablation: does seeking loud perturbations help, using within-line information only? This is the fair control for `effect_weighted` |
| `diversity` | k-centre; the peer project's only policy that replicated (on RPE1) |
| `typiclust` | Hacohen et al.'s low-budget strategy, implemented as published (cluster, discard covered clusters, query the densest member of each of the largest remaining) and named, because it is already a baseline in this literature |
| `donor_typiclust` | the same algorithm in the paired screen's response space |
| `effect_weighted` | the contribution |
| `donor_strength` | ablation: the measurability prior with the coverage term removed |

## 5. Uncertainty — and the number that is usually missing

Per-target absolute error here is dominated by effect size: a loud perturbation has a large
error because it has a large response. An "uncertainty" estimator can therefore post a
respectable rho against MAE while knowing nothing about reliability. So three numbers are
reported per estimator rather than one:

* `rho_mae` — against held-out absolute error. The rubric's number.
* `rho_effect` — against the true response norm. The confound, shown.
* `rho_normalised` — against error **divided by** response norm. Whether the estimator
  knows anything beyond loudness.

The fitted `estimated_mae` head reaches rho +0.391 (K562) and +0.404 (RPE1), above the
+0.274 the peer project reports. But its `rho_normalised` is **−0.43 / −0.49**: almost all
of it is effect-size re-discovery, and loud perturbations are in fact *relatively better*
predicted. So a second head is fitted directly on error-per-unit-response, which reaches
`rho_normalised` **+0.47 / +0.52** — and that is the one a biologist triaging a shortlist
actually needs, because the question is "can I trust the shape of this prediction", not
"is this gene loud".

Both are named as absolute-error estimates including measurement noise, presented as three
coarse bands, and never used to gate anything.

## 6. Related work, and what is deliberately not built

Cited, not implemented: **TDAL** (arXiv:2610.22122) learns the acquisition function online
by temporal-difference learning from a single screening trajectory — a fixed schedule is a
crude approximation of what it learns, and that is stated as a limitation, not glossed.
**DiscoBAX** and **PoH** are the precedents for a factored strength × diversity score.
**PerturbMap** (arXiv:2607.28090) fits an affine ridge response map between contexts by
centering paired coordinates — the closest published relative of the anchor term here,
though it addresses a single perturbation moved between contexts rather than a prior over a
whole screen. **STATE**, **GEARS**, **TxPert**, **GenePT** are reference architectures, not
things to fine-tune in a day on 4 GB of VRAM. No single-cell foundation model is touched,
per §1.
