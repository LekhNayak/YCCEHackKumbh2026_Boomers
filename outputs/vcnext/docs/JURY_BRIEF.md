# Jury brief — Virtual Cell with a paired-screen prior

Plain-language walkthrough. Every number here is in `EVAL_REPORT.md` with its method.

---

## 1. The problem, in one breath

A cell is a machine with ~20,000 switches. Flip one off and thousands of other things
change. Measuring what happens costs real money and real weeks of lab time.

The task has two halves:

1. **Predict** what happens when you switch off a gene nobody has switched off yet.
2. **Choose** which 20 genes to actually measure next — ten times in a row, 200 experiments
   total — against a hidden oracle that only answers what you ask.

Half two is worth more points than half one (30 vs 25), and it is the half that matters in
a real lab, because a lab's scarce resource is not compute, it is experiments.

## 2. The data

Replogle et al. (2022) switched off ~2,000 genes one at a time, in **two different cell
lines** — K562 (a leukaemia line) and RPE1 (a retinal line) — and measured ~8,500 genes'
response each time.

Two facts about this data drive everything:

- The numbers are already **"change versus a normal cell"**, standardised. There is no
  route back to absolute expression, and we never claim one.
- **2,055 of K562's 2,057 genes were also screened in RPE1.** Same gene, same kind of
  experiment, different cell. That overlap is 99.9%.

## 3. The idea

Everyone in this field gives their model *descriptions* of a gene: Gene Ontology terms,
STRING interaction networks, protein-language embeddings. IterPert, GraphReach and
GeneDisco all do this.

> **The analogy:** an annotation graph is a gene's Wikipedia page. A paired screen is
> having already run the experiment, on a different patient.

We use the second cell line's **measured answer** as the prior. Not a description of the
gene — the actual transcriptome-wide response to knocking that same gene down.

It is used in two places, and §7b shows they are separable: inside the **model**, to predict
a response, and inside the **choosing**, to decide which experiment to run next. The second
is the part no prior work does, and the part that survives when the first is removed.

How much signal is in it? Same gene across the two lines has response similarity
**0.180**, against **0.052** for randomly matched genes (0.291 vs 0.083 among strong
effects). That is: clearly informative, and far too weak to just copy. So the model has to
*calibrate* the transfer, not apply it.

## 4. What was built

**Not a neural network.** Kernel ridge regression with a transfer anchor — closed form, no
gradient descent, two tuned knobs. This was a deliberate choice: Ahlmann-Eltze, Huber &
Anders (*Nature Methods*, Aug 2025) tested five foundation models and found **none beat a
simple linear baseline** at this exact task.

The prediction splits into two named parts:

```
prediction = average response
           + 1.25 x  SHARED      part  (what the other cell line says)
           +         SPECIFIC    part  (what this cell line's own data says)
```

Keeping them separate was the point. The Virtual Cell Challenge organisers reported that
leading methods recover the shared-across-cell-lines component but miss the
cell-line-specific one. Here they are two measurable terms: shared accounts for 39% of the
predicted signal on K562, 35% on RPE1. We can say which part of any prediction came from
where — a black box cannot.

**Honest detail worth volunteering:** feeding the other cell line's numbers in raw made the
ranking metric go up and the error metric go *badly* down (0.105 → 0.469). The other line
is on its own scale. So we fit, for each of the 8,563 measured genes separately, how much
that gene's donor value should be trusted — ridge-shrunk, so a gene the donor does not
predict contributes zero instead of noise.

## 5. The two problems we solved that others have not

### Problem 1: half the experiments are unreadable

**53.5% of K562 genes, when switched off, do not move the cell more than background noise
does.** You pay full price for the experiment and learn nothing. A random batch of 20 buys
roughly 9 usable rows out of 20.

### Problem 2: nobody can tell which ones in advance — but the other cell line can

**Donor effect size predicts recipient measurability at AUC 0.826** (0.802 on RPE1), using
zero labels. Pick the top 200 by that score and 87% are measurable, versus 46.5% at random.

So the acquisition function doesn't ask "which experiment am I most uncertain about?" It
asks **"which experiment will actually produce a readable answer?"** — and the paired screen
is what makes that question answerable before you spend the money.

The correction itself is not ours: Robinson, Tax, Mudd & Guy (2024) formulated weighting
acquisition by probability of obtaining a usable label. **What is ours is that the
correction was unusable on this problem until a paired screen supplied the predictor it
needs.**

## 6. The results

### Prediction (Stage 1), scored on held-out genes

| | K562 | RPE1 |
|---|---:|---:|
| Required baseline (perturbation mean) | 0.500 | 0.500 |
| Best single-cell-line model | 0.594 | 0.596 |
| **Ours, with the paired screen** | **0.650** | **0.650** |
| Teammate's submitted ensemble | 0.582 | 0.585 |

Better on ranking, error and differential-expression **at the same time**, both lines — not
one metric traded against another. Re-run on five different random gene splits with the
settings frozen: **+0.053 ± 0.012** and **+0.051 ± 0.006**, positive 5 times out of 5.

### Experiment selection (Stage 2), 10 rounds x 20 genes

| | K562 | RPE1 |
|---|---:|---:|
| Best policy, gain over random selection | **+0.0102** | **+0.0106** |
| Starting subsets where it beats the noise band | **3 / 3** | **3 / 3** |
| Share of chosen batch that is actually readable | 0.85 | 0.96 |
| (random selection gets) | 0.47 | 0.68 |

Two numbers that agree to within 3% across two different cell lines, two different donors,
and very different noise levels.

### Knowing when it is wrong (Stage 3)

Predicted error correlates with actual error at **ρ = 0.39 / 0.40** (teammate's comparable
figure: 0.27). Sorting predictions into low / medium / high risk bands gives actual errors
of 0.081 / 0.098 / 0.125 — monotone, so the bands mean something.

## 7. We attacked our own result from four directions

A fair jury should press on this: *"Your winning strategies all chase genes with big
effects. Maybe big effects are just easy, and the second cell line is decoration."*

That is the right question, so we tried three different ways to remove the paired screen,
plus one check that it was not quietly making things worse.

### 7a. Remove it from everything

Blank the paired screen, refit the model single-line, rerun the identical policies.

| K562 | with paired screen | without |
|---|---:|---:|
| Gain from chasing big effects | **+0.0071** | **+0.00001** |
| Starting subsets clearing the noise band | **3 / 3** | 1 / 3 |
| Share of chosen batch that is readable | **0.81** | 0.55 |

**Chasing big effects stops working entirely.** The reason is the bottom row: a single-line
model cannot tell in advance which experiments will produce a readable answer. It gets 0.55,
barely above random's 0.47.

### 7b. Remove it from the model, but leave it in the *choosing*

The sharper question is *which half* needs it. So we took the paired screen out of the
predictor completely — the model becomes the ordinary single-cell-line model everyone else
has — while the experiment-selection step kept it.

| | predictor | chooser | K562 gain | RPE1 gain |
|---|---|---|---:|---:|
| Full method | paired screen | paired screen | +0.0102 **3/3** | +0.0105 **3/3** |
| **Model stripped** | **single-line** | paired screen | **+0.0090 3/3** | **+0.0089 3/3** |
| Nothing | single-line | single-line | +0.00001 1/3 | −0.0009 1/3 |

**85–88% of the benefit survives throwing the paired screen out of the model entirely.**

This is the most useful result in the project, and it is the one to lead with. The two
effects separate cleanly:

* The paired screen **in the model** is worth a flat **+0.055** on prediction quality.
* The paired screen **in the choosing** is worth **+0.009** over random selection, *and it
  works with anybody's model, unchanged.*

So the claim is not "adopt our model." It is: **keep your model, change which experiment you
run next, and you get most of the benefit.** That is a far easier thing for a real lab to
act on.

### 7c. Replace it with the best within-cell-line substitute

If a cell line could predict its *own* readability, no second cell line would be needed. It
has one plausible internal signal: genes that swing hard when *other* genes are switched off
— hub genes, ribosome, proteasome — ought to produce big responses when switched off
themselves. We tested it.

| Predicting "will this experiment be readable" | K562 | RPE1 |
|---|---:|---:|
| Fraction of experiments that are unreadable | **53.5%** | 34.4% |
| **Second cell line** (AUC, 0.5 = coin flip) | **0.797** | **0.730** |
| Best within-line signal (AUC) | 0.555 | 0.607 |

Run as a selection strategy, it scores **−0.0006 and clears 0 of 3 starts on K562**, and is
unstable on RPE1 (positive twice, 1.6 standard deviations *negative* on the third start).

Note where it fails. **The within-line signal is weakest exactly where the problem is
hardest** — at chance on K562, where over half the experiments are wasted; weakly useful on
RPE1, where only a third are. Where a readability correction is worth the most, a cell line
has the least ability to supply it for itself.

That is the sharpest statement of this project's finding, and it is a negative result about
a method we would have *preferred* to work — a method needing no second cell line would be
strictly easier to deploy.

### 7d. Does the prior make both cell lines look the same?

One more way this could have been quietly wrong. The Virtual Cell Challenge 2026 wrap-up
reports a field-wide failure: predictions are far less cell-line-specific than real biology
(cross-line similarity 0.77–0.89 predicted, against 0.55 real). Borrowing from another cell
line is the most obvious way to cause exactly that.

| K562 vs RPE1, same gene | similarity |
|---|---:|
| Trivial average-response baseline | 0.488 |
| **Our predictions** | **0.292** |
| Reality | 0.195 |

Our excess similarity is **+0.097**, against the field's **+0.22 to +0.34**. The paired
screen does not collapse the two cell lines together — and the *trivial baseline* is the
over-similar one. (42 shared targets, so directional rather than tight.)

## 8. What we got wrong, and are saying out loud

- **The prediction idea is not novel.** Luan, Chen, Yu & Yang (bioRxiv, Oct 2026) use
  same-gene responses from another cell background as their transfer source, without
  annotation graphs. An earlier draft of our method document claimed nobody did this. That
  was wrong and is corrected.
- **Nor is the acquisition idea, and this is our second correction.** We previously wrote
  that no prior work puts a paired screen inside the selection loop. IterPert does: its
  first prior modality is *"Additional Perturb-seq data … mean pseudo-bulk expression
  change"* from another cell context. We had read that paper as using annotation priors
  only, and cited it that way. It does not, and the claim is withdrawn. What we can still
  defend is narrower and measured rather than asserted: IterPert uses the cross-context
  response as a *similarity kernel* and selects by max-min *diversity*; we reduce it to a
  per-candidate *magnitude* and select by rank. We ran both on the same prior and the same
  budget — **+0.01024 / +0.01054 (3/3, 3/3) for ranking versus +0.00149 / +0.00319 (1/3,
  1/3) for the diversity form.** About seven times apart, with only one of them reliably
  clearing random. Note also the budget: IterPert benchmarks 100 per round over 5 rounds;
  this task is 20 per round over 10.
- **Our declared primary policy is beaten by its own ablation**, on both cell lines. We did
  not quietly relabel the winner, because choosing it after seeing the test numbers is the
  exact selection bias the protocol was designed to prevent. Both are reported.
- **Uncertainty sampling is not "harmful", only "no better than random"** — it is negative
  on K562 but slightly positive on RPE1. An earlier statement of ours was too strong.
- **The official scorer cannot score this dataset.** `cell-eval2` rejects negative values,
  and this data is already a signed change versus control. Our metric is a faithful
  reimplementation of the published formula; measured agreement against the official tool
  on data it *does* accept is Spearman 0.76. Reported as agreement, never as equivalence.

## 9. The limitation we lead with

**69 of 359 RPE1 genes were never screened in K562. On those, the model is at chance
(0.500).** The paired screen is the entire gain; without a donor row there is nothing to
transfer. We report the covered and orphan groups separately rather than averaging them
into one flattering number.

This also bounds the method: it is transductive. A gene never screened in *either* line has
no row and no donor, and this approach has nothing to say about it.

## 10. Why no data leakage

When scoring a held-out K562 gene, **nothing from the K562 file is read for that gene** —
its RPE1 row is read. Both files are named approved inputs by the challenge handbook. The
transfer direction is asserted in code at construction time and the donor cell line is
recorded, so a scoring run cannot silently read its own file. Every fitted quantity is
estimated from observed rows only. The `final` partition has never been read, by anything.

Live-stage proof: the judge picks a seed, the service mints a fresh blind split in
milliseconds, asserts leakage-freeness, and runs the full 10-round loop against it.

## 11. References

| Used for | Source |
|---|---|
| The data | Replogle et al., *Cell* 185(14):2559–2575, 2022 |
| Why we didn't use deep learning | Ahlmann-Eltze, Huber & Anders, *Nature Methods* 22(8):1657–1661, 2025 |
| Why uncertainty sampling should lose at low budget | Hacohen, Dekel & Weinshall, *ICML* 2022, PMLR v162:8175–8195 |
| Why prior knowledge is the lever in Perturb-seq design; and prior art for a measured cross-context prior in acquisition | IterPert — Huang et al., bioRxiv 2023.12.12.571389 |
| One-shot submodular coverage selection (and why it does not fit this budget) | GraphReach — Panagopoulos et al., arXiv:2503.14571 |
| Frozen foundation-model gene features below a random-feature control on K562/RPE1 | Shoeibi & Yousefi, arXiv:2608.00152 |
| Weighting acquisition by probability of a usable label | Robinson, Tax, Mudd & Guy, 2024 |
| The centering coefficient; and concurrent paired-screen work | Luan, Chen, Yu & Yang, bioRxiv 10.64898/2026.10.20.760514v1, Oct 2026 |
| Public benchmark placement | AdaPert, arXiv:2602.18885 |

## 12. Likely jury questions

**"Isn't using the other cell line cheating?"**
No. Both datasets are named approved inputs. When scoring a held-out K562 gene we read its
RPE1 row, never its K562 row. The direction is asserted in code and audited per run. And if
you still object to it being inside the model — §7b — we can hand you a **fully single-line
model** that still passes the selection test 3/3 on both cell lines.

**"But the challenge says *unseen* perturbation."**
Fair, and we say so plainly: this is cross-context transfer, not prediction of a gene unseen
everywhere. That is also what the field's flagship benchmark rewarded. Virtual Cell
Challenge 2026 was billed as zero-shot cross-cell-line, and **299 of its 300 test genes
already appeared in public screens — 277 of them in the very K562 file we use.** First,
second and third place were all cross-line transfer methods. We additionally report the
genes where transfer is *unavailable* (§9), which the leaderboard entries do not.

**"Why not a foundation model?"**
*Nature Methods* 2025 tested five and none beat a simple linear baseline at this task. At
VCC 2026 one public team measured their foundation-model component at 12% of gains, and
removing it changed their score by −0.0003. Our model is small, deterministic and auditable.

**"What's actually new?"**
Less than we first claimed, and we corrected the documentation twice rather than once. The
prediction half is convergent with an October 2026 preprint. The acquisition half uses a
prior that IterPert also uses. What we can defend is the *form*: the same paired screen,
used as a magnitude ranking rather than as a diversity kernel, is about seven times better
at this budget — +0.0102/+0.0105 against +0.0015/+0.0032 — and §7 shows the gain is caused
by the policy, not by a better predictor being queried (85–88% of it survives removing the
paired screen from the model). A measured factor of seven between two uses of one prior is a
smaller claim than "nobody has done this", and unlike that claim it is checkable.

**"How do you know it's not just picking easy genes?"**
§7a — we removed the paired screen and the strategy stopped working. §7c — we replaced it
with the best within-cell-line substitute and that failed too, worst on the harder cell
line.

**"Does borrowing from another cell line make your two predictions look alike?"**
§7d — we checked, because that is the field's known failure mode. Our excess similarity is
+0.097 against the field's +0.22 to +0.34, and the trivial baseline is more over-similar
than we are.

**"What happens when it's wrong?"**
We report it. Error correlates with our risk estimate at rho about 0.40, the risk bands are
monotone, and genes with no donor row are forced into the bottom reliability band in the UI
rather than being given a flattering score.

**"What would you do next?"**
A per-gene effect-size head. We measured the headroom rather than guessing: handing the
model perfect magnitudes cuts error 31% on K562 and 43% on RPE1, while perfect directions
only cut it 21% and 20% — directions are already 83% right. It is also what the VCC 2026
runner-up built. We did not have time to build, tune and validate it without burning our one
untouched holdout, so it is future work with a measurement attached rather than a guess.
