# MED-01 — EVAL_REPORT

**Entry:** Virtual Cell with a paired-screen prior.
**Datasets:** `K562_essential_normalized_bulk_01.h5ad` (fingerprint `79766954:620e1b0352f02d0f`)
and `rpe1_normalized_bulk_01.h5ad` (`95350546:bcc5936126bc9a9b`), Replogle et al. 2022.
**Partitions:** `virtualcell.splits.make_target_splits`, split seed 20261218, five-way
45/15/10/15/15 over *target genes* (replicates collapsed before splitting, so a P1/P2/P1P2
replicate cannot straddle a split by construction).
**Scored on:** `dev`. `train` fits, `val` selected the two transfer knobs, `calib` fitted the
risk heads, **`final` has never been read.**

Read `docs/LIMITATIONS.md` before quoting any number here. The three that matter most:
the paired-screen prior is the entire Stage 1 gain and the model is at chance without it;
`dev` has been examined repeatedly and is not a blind estimate; and PDS/DES/delta-Pearson
are reimplementations and surrogates with stated agreement, because **`cell-eval2` cannot
score this dataset at all** (§5).

---

## 0. The claim

A paired screen in the other cell line is a stronger frozen prior than an annotation graph,
for *both* halves of this task. The *prediction* half is convergent with concurrent work
(Luan et al., bioRxiv 10.64898/2026.10.20.760514v1, Oct 2026, use same-target responses
from another cell background and no annotation graph). The *acquisition* half is **also**
convergent, and an earlier version of this report said otherwise: IterPert's first prior
modality is measured mean pseudo-bulk response from another Perturb-seq context, which is the
same prior inside a selection loop. What survives is narrower and measured — IterPert uses it
as a *similarity kernel* and selects by max-min *diversity*; this entry reduces it to a
per-candidate *magnitude* and selects by rank, and at this budget the two differ by about
sevenfold (+0.01024/+0.01054 at 3/3 versus +0.00149/+0.00319 at 1/3). §2.7 and §2.8 are the
controls that earn it. See `docs/METHOD.md` §2. 2,055 of K562's 2,057 targets were also screened in RPE1
over a shared panel of 7,226 genes. Same-gene cross-line response cosine is **0.180 against
0.052** for randomly paired genes (0.291 vs 0.083 restricted to pairs where both lines clear
their own noise floor) — informative enough to rank by, far too weak to copy.

The claim is tested in both directions. Blanking the prior reduces the predictor to the
single-line comparison model bit-for-bit (max |diff| 0.00e+00, `tests/test_vcnext.py`), and
the donor-free Stage 2 control (§2.7) shows the acquisition gain disappearing with it: the
paired screen is load-bearing, not decorative.

---

## 1. Stage 1 — prediction fidelity

### 1.1 Control: the harness reproduces the comparison model exactly

Before any claim of improvement, the single-line kernel was reimplemented here and scored
on the same partition with the same metric code. It reproduces the comparison entry's
reported kernel-ridge figures **to five decimals on both PDS variants, on both cell lines**:

| | this harness, `kernel_response+name` | comparison entry, kernel ridge |
|---|---|---|
| K562 PDS cosine | 0.61450 | 0.61450 |
| K562 PDS L1 | 0.59446 | 0.59446 |
| RPE1 PDS cosine | 0.58409 | 0.58409 |
| RPE1 PDS L1 | 0.59637 | 0.59637 |

So the difference between that row and the rows below is the paired-screen prior, not a
difference of evaluation.

### 1.2 Ablation ladder — K562 dev, 309 targets, 8,563 readouts

Each row adds exactly one term. Higher is better except MAE.

| Predictor | PDS L1 ↑ | PDS cosine ↑ | MAE ↓ | DES* ↑ | Δ-Pearson* ↑ | dispersion | PDS L1, measurable only |
|---|---:|---:|---:|---:|---:|---:|---:|
| Control (zero) | 0.50000 | 0.50000 | 0.11297 | 0.00000 | −1.00000 | 0.000 | 0.50000 |
| **Perturbation-Mean** (mandatory) | 0.50000 | 0.50000 | 0.11260 | 0.76034 | 0.44848 | 0.000 | 0.50000 |
| **Ridge-Linear** (mandatory) | 0.53568 | 0.56358 | 0.11411 | 0.74454 | 0.43939 | 1.081 | 0.55368 |
| kernel, response block only | 0.53962 | 0.55281 | 0.11055 | 0.77049 | 0.48144 | 0.748 | 0.55663 |
| + symbol-prefix block *(= the comparison model)* | 0.59446 | 0.61450 | 0.11014 | 0.79108 | 0.52785 | 1.242 | 0.64365 |
| **+ cross-line donor kernel** | 0.63405 | 0.67841 | 0.10484 | 0.82715 | 0.60955 | 1.462 | 0.70137 |
| **+ calibrated donor anchor** *(submitted)* | **0.65023** | **0.71659** | **0.10452** | **0.83954** | 0.64522 | 1.648 | **0.72570** |
| + symbol-prefix block as well | 0.66831 | 0.73197 | 0.10656 | 0.83570 | 0.64326 | 1.788 | 0.74086 |
| donor anchor alone, no kernel | 0.52483 | 0.62248 | 0.11084 | 0.80687 | 0.55800 | 0.853 | 0.55112 |

### 1.3 Ablation ladder — RPE1 dev, 359 targets, 8,747 readouts

| Predictor | PDS L1 ↑ | PDS cosine ↑ | MAE ↓ | DES* ↑ | Δ-Pearson* ↑ | dispersion | PDS L1, measurable only |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Perturbation-Mean** (mandatory) | 0.50000 | 0.50000 | 0.16123 | 0.79571 | 0.60747 | 0.000 | 0.50000 |
| **Ridge-Linear** (mandatory) | 0.53705 | 0.52582 | 0.16126 | 0.77856 | 0.58369 | 0.547 | 0.54028 |
| kernel, response block only | 0.54199 | 0.52378 | 0.15782 | 0.79452 | 0.61865 | 0.444 | 0.54570 |
| + symbol-prefix block *(= the comparison model)* | 0.59637 | 0.58409 | 0.15721 | 0.79621 | 0.63528 | 0.692 | 0.61034 |
| **+ cross-line donor kernel** | 0.64043 | 0.61663 | 0.14906 | 0.80871 | 0.64862 | 0.825 | 0.65828 |
| **+ calibrated donor anchor** *(submitted)* | **0.65039** | **0.64079** | **0.14854** | **0.81662** | 0.67174 | 0.908 | **0.67131** |
| + symbol-prefix block as well | 0.66641 | 0.65884 | 0.15117 | 0.81419 | 0.68001 | 0.991 | 0.68549 |
| donor anchor alone, no kernel | 0.51997 | 0.57788 | 0.15865 | 0.81475 | 0.65496 | 0.427 | 0.52977 |

### 1.4 Stage 1 gate

The handbook fails Stage 1 for any model that collapses to the dataset average or does not
**strictly** beat Perturbation-Mean on PDS. The submitted model beats **both** mandatory
baselines on **PDS, MAE and DES simultaneously**, on both cell lines:

| vs | PDS L1 | PDS cosine | MAE | DES* |
|---|---|---|---|---|
| K562, vs Perturbation-Mean | +0.15023 | +0.21659 | −0.00808 (−7.2%) | +0.07920 |
| K562, vs Ridge-Linear | +0.11455 | +0.15301 | −0.00959 (−8.4%) | +0.09500 |
| RPE1, vs Perturbation-Mean | +0.15039 | +0.14079 | −0.01269 (−7.9%) | +0.02091 |
| RPE1, vs Ridge-Linear | +0.11334 | +0.11497 | −0.01272 (−7.9%) | +0.03806 |

Not collapsed: dispersion ratio 1.648 (K562) and 0.908 (RPE1) against 0.000 for the
perturbation mean.

> **These rows are the model at deviation gain 1.0.** The *served* operating point applies a
> per-line gain (K562 1.4, RPE1 1.3) and is documented in §1.5b, which reports the whole
> sweep, both gate columns and the out-of-sample replication. The gate above is cleared at
> both operating points; §1.5b states what the gain costs as well as what it buys.

### 1.5 Selection, and what the gate cost

`centering = 1.25` and `donor_weight = 0.4` were chosen on `val` over a 10×6 grid, under two
gates: the configuration must beat Perturbation-Mean on **both** MAE and DES, and must sit
within 0.5% of the best MAE anywhere in the grid. The **ungated PDS argmax was
`centering = 3.0, donor_weight = 2.4`**, worth roughly +0.04 further PDS-L1 on val — and
rejected, because without the MAE tolerance the argmax walks up the centering axis and buys
discrimination with response scaling, the failure mode bioRxiv 10.64898/2026.10.20.760514v1
documents for L1-PDS. Both picks are recorded in `outputs/stage1/stage1_report.json`.

### 1.5b The deviation gain — the served operating point

The model is **under-dispersed**: at gain 1.0 its dispersion ratio is 1.648 against a ground
truth of 3.691 on K562, and it calls 93 DEGs where the real median is 991. Scaling the
deviation from the fitted mean moves it toward the truth:

    x = mean + (pred - mean) * g       then     x[i, target_col[i]] = dip

This is **not** the centering coefficient and the distinction is the reason it is allowed
here. Centering changes the *composition* of the prediction — how much of it is the donor
anchor — so pushing it up makes the model a donor copy and MAE explodes, which is exactly
why §1.5's ungated argmax was rejected. The gain changes *amplitude only*: direction and
composition are untouched, and the on-target dip is restored after scaling.

**Selection rule, fixed before the numbers** (`scripts/15_gain_selection.py`): maximise
`val` PDS-L1 subject to `val` MAE ≤ Perturbation-Mean `val` MAE **and** `val` DE-direction ≥
Perturbation-Mean `val` DE-direction. Both constraints are the handbook's mandatory-baseline
requirement, not a self-imposed tolerance. Selected per line.

**K562** — val gates: MAE ≤ 0.11713, DE-direction ≥ 0.76266

| gain | val PDS-L1 | val MAE | val DE-dir | gate | dev PDS-L1 | dev DE-dir | dev disp |
|---|---|---|---|---|---|---|---|
| 1.0 | 0.65590 | 0.10828 | 0.81976 | pass | 0.65022 | 0.83954 | 1.648 |
| 1.1 | 0.66562 | 0.10887 | 0.81257 | pass | 0.66297 | 0.83318 | 1.825 |
| 1.2 | 0.67405 | 0.10975 | 0.80418 | pass | 0.67524 | 0.82784 | 2.003 |
| 1.25 | 0.67800 | 0.11031 | 0.80135 | pass | 0.68151 | 0.82517 | 2.093 |
| 1.3 | 0.68257 | 0.11093 | 0.79722 | pass | 0.68758 | 0.82355 | 2.184 |
| **1.4** | 0.68945 | 0.11237 | 0.79008 | **pass — shipped** | **0.69781** | 0.81849 | 2.368 |
| 1.55 | 0.69855 | 0.11500 | 0.78233 | pass on this seed | 0.71114 | 0.81265 | 2.648 |
| 1.7 | 0.70672 | 0.11814 | 0.77399 | **MAE fail** | 0.72245 | 0.80591 | 2.933 |
| 1.85 | 0.71413 | 0.12172 | 0.76724 | MAE fail | 0.73144 | 0.80021 | 3.223 |
| 2.0 | 0.72092 | 0.12568 | 0.76189 | MAE fail | 0.73857 | 0.79603 | 3.518 |

**RPE1** — val gates: MAE ≤ 0.16016, DE-direction ≥ 0.79135

| gain | val PDS-L1 | val MAE | val DE-dir | gate | dev PDS-L1 | dev DE-dir | dev disp |
|---|---|---|---|---|---|---|---|
| 1.0 | 0.65340 | 0.14714 | 0.81392 | pass | 0.65039 | 0.81662 | 0.908 |
| 1.1 | 0.66355 | 0.14798 | 0.80837 | pass | 0.66092 | 0.81104 | 0.998 |
| 1.2 | 0.67308 | 0.14923 | 0.80275 | pass | 0.67024 | 0.80549 | 1.089 |
| 1.25 | 0.67795 | 0.15001 | 0.79925 | pass | 0.67437 | 0.80216 | 1.134 |
| **1.3** | 0.68237 | 0.15089 | 0.79583 | **pass — shipped** | **0.67822** | 0.79973 | 1.180 |
| 1.4 | 0.69099 | 0.15292 | 0.79007 | **DE-direction fail** | 0.68520 | 0.79307 | 1.270 |
| 1.55 | 0.70207 | 0.15663 | 0.78069 | DE-direction fail | 0.69446 | 0.78470 | 1.406 |
| 1.7 | 0.71196 | 0.16105 | 0.77147 | MAE fail | 0.70141 | 0.77672 | 1.542 |
| 1.85 | 0.72053 | 0.16608 | 0.76372 | MAE fail | 0.70675 | 0.76871 | 1.678 |
| 2.0 | 0.72727 | 0.17164 | 0.75592 | MAE fail | 0.71129 | 0.76108 | 1.814 |

**The two lines bind on different constraints**: K562 runs out of MAE headroom, RPE1 runs
out of DE-direction headroom. That is not a tuning artefact — RPE1's DE-direction baseline
(0.79135) sits far closer to the model's value than K562's (0.76266) does, so RPE1 has less
room to trade direction for discrimination.

#### A selected gain is not a validated gain

On seed 20261218 the rule selected **1.55 on K562**. That is not what ships. A selection run
cannot also be its own validation, so each candidate was re-tested with everything frozen on
the `dev` panel of five split seeds, and required to beat Perturbation-Mean on PDS-L1, MAE
**and** DE-direction simultaneously on all five (`scripts/16_gain_replication.py`):

| K562 gain | dev PDS-L1 (5 seeds) | all three | dir margin, min | MAE margin, min |
|---|---|---|---|---|
| 1.25 | 0.67392 ± 0.01237 | 5/5 | +0.03322 | +0.00420 |
| 1.3 | 0.67894 ± 0.01259 | 5/5 | +0.02858 | +0.00351 |
| **1.4** | **0.68768 ± 0.01308** | **5/5** | +0.02222 | +0.00197 |
| 1.55 | 0.69919 ± 0.01398 | **4/5** | +0.01388 | **−0.00074** |
| 1.7 | 0.70895 ± 0.01463 | 1/5 | +0.00637 | −0.00389 |
| 1.85 | 0.71739 ± 0.01499 | 0/5 | −0.00009 | −0.00744 |

| RPE1 gain | dev PDS-L1 (5 seeds) | all three | dir margin, min | MAE margin, min |
|---|---|---|---|---|
| 1.25 | 0.66335 ± 0.00689 | 5/5 | +0.00636 | +0.00829 |
| **1.3** | **0.66760 ± 0.00689** | **5/5** | +0.00305 | +0.00737 |
| 1.4 | 0.67505 ± 0.00678 | **3/5** | −0.00328 | +0.00525 |
| 1.55 | 0.68517 ± 0.00663 | 0/5 | −0.01210 | +0.00147 |

**Gain 1.55 on K562 was selected and then rejected.** On split seed 777 its dev MAE is
0.11875 against a Perturbation-Mean of 0.11801 — it crosses a *mandatory* gate on one
partition in five. The shipped value is therefore **1.4**, the highest gain clearing all
three gates on 5/5 seeds. RPE1's 1.3 cleared 5/5 and ships as selected; its 1.4 fails
DE-direction on 2 of 5.

Note the selection rule itself is only moderately stable — across the five seeds it would
have chosen 1.4 twice and 1.55 three times on K562, and 1.3 once and 1.4 three times on
RPE1. That instability is the reason the replication gate exists, and it is why the shipped
numbers are the 5/5 survivors rather than the per-seed argmax.

#### What the gain buys, and what it costs

Scored with the comparison entry's own `Evaluator`, at the served gains
(`outputs/peer_evaluator_comparison.json`):

| K562 dev (309) | vcnext @1.4 | phase30 | phase26 | Pert-Mean | truth |
|---|---|---|---|---|---|
| pds_cosine | **0.79535** | 0.66749 | 0.61962 | 0.500 | 1.0 |
| pds_l1 | **0.69781** | 0.61233 | 0.56317 | 0.500 | 1.0 |
| mae | **0.10863** | 0.11248 | 0.10735 | 0.11260 | 0 |
| des_overlap_proxy | **0.20299** | 0.14396 | 0.10270 | 0.000 | 0.948 |
| des_offtarget_proxy | **0.14237** | 0.07504 | 0.02728 | 0.000 | 0.909 |
| direction_at_de_proxy | **0.81849** | 0.75879 | 0.79864 | 0.76034 | 1.0 |
| delta_pearson_degs_proxy | **0.62070** | 0.48620 | 0.53796 | 0.44848 | 1.0 |
| dispersion_ratio | **2.368** | 2.046 | 1.097 | 0.000 | 3.691 |
| mean_pred_calls | **216.6** | 194.9 | 31.0 | 0.0 | 540.6 |

| RPE1 dev (359) | vcnext @1.3 | phase30 | phase26 | Pert-Mean | truth |
|---|---|---|---|---|---|
| pds_cosine | **0.68939** | 0.61584 | 0.58172 | 0.500 | 1.0 |
| pds_l1 | **0.67822** | 0.61762 | 0.59402 | 0.500 | 1.0 |
| mae | **0.15297** | 0.15967 | 0.15670 | 0.16123 | 0 |
| des_overlap_proxy | **0.17935** | 0.13296 | 0.11657 | 0.003 | 0.961 |
| des_offtarget_proxy | **0.16476** | 0.12460 | 0.09472 | 0.003 | 0.944 |
| direction_at_de_proxy | 0.79973 | 0.77898 | **0.80879** | 0.79571 | 1.0 |
| delta_pearson_degs_proxy | 0.63986 | 0.60051 | **0.64157** | 0.60747 | 1.0 |
| dispersion_ratio | **1.180** | 1.013 | 0.662 | 0.000 | 1.837 |
| mean_pred_calls | **488.4** | 405.1 | 248.6 | 1.0 | 1240.8 |

On K562 the gain closes the last two gaps: at gain 1.0 the comparison entry's Phase 3.0 held
both calibration diagnostics (dispersion 2.046 vs our 1.648, calls 195 vs our 93); at 1.4 we
hold all nine. **On RPE1 it costs two.** The gain trades DE-direction for discrimination, and
on RPE1 that is enough to hand `direction_at_de_proxy` (0.80879) and
`delta_pearson_degs_proxy` (0.64157) back to the comparison entry's *earlier* Phase 2.6. At
gain 1.0 we held both (0.81662, 0.67174). This is a real cost of the published operating
point and is not netted out of the summary: against Phase 3.0, the entry's own current model,
we lead on all nine metrics on both lines; against its Phase 2.6 we lead on seven of nine on
RPE1.

Both lines clear every mandatory-baseline gate at the served gain, on 5/5 split seeds.

**The gain does not depend on which PDS the scorer uses.** The handbook says "cell-eval2
PDS" without naming the variant, and `cell_eval2` 0.22.0's own `vcc2026` profile scores
`pds_cosine`, not `pds_l1` — so the objective this sweep maximised could have been the wrong
one. It is not: both variants rise monotonically with the gain on both lines, so the binding
constraint is the gate rather than the objective, and the highest 5/5-safe gain is the same
under either. K562 1.4 gives dev PDS-L1 0.68768 ± 0.01308 and dev PDS-cosine 0.78914 ±
0.01294; RPE1 1.3 gives 0.66760 ± 0.00689 and 0.68571 ± 0.00705. No re-tuning was needed.

### 1.5c A magnitude head, and why it failed

Three of the six scored `vcc2026` members in `cell_eval2` 0.22.0 are bounded above by how
many genes a prediction calls relative to the reference's budget — `de_sig_jaccard` is
`|R∩P|/|R∪P|`, `de_direction_fidelity_yield_raw` is `k / max(n_pred, n_conf)`, and
`de_direction_reach_raw` normalises by `N_conf`. MED-01 scores pseudobulk *proxies* rather
than those Wilcoxon metrics, so the numbers do not transfer, but the structure does and the
proxy shows it: `des_overlap_proxy` is 0.203 against a truth ceiling of 0.948. At the shipped
gains we call 217 (K562) and 488 (RPE1) genes where the real medians are 991 and 2130. The
field's documented failure is over-calling by 3–100×; ours is the mirror image.

The global gain is the only lever on call count and it is blunt — it multiplies the genes that
should be zero by the same factor as the genes that respond. So a **per-gene and per-target
magnitude head** was fitted on `calib` (the partition reserved for post-hoc calibration, the
same one the uncertainty head uses; `train` is unusable because the kernel ridge interpolates
its own training rows). The family was deliberately **nested on the shipped operating point**:
`a_j = (Σv·y + λ·g₀·Σv²) / ((1+λ)·Σv²)` reduces to `a_j = g₀` at `λ = ∞`, so the head could
only be adopted by beating its own degenerate case.

**It does not, on either line, in any arm, at any shrinkage** (`scripts/17_magnitude_head.py`,
`outputs/magnitude_head.json`). K562, `val` gates MAE ≤ 0.11713 and DE-direction ≥ 0.76266:

| arm | λ | val PDS-L1 | val MAE | val DE-dir | dev calls | dev overlap |
|---|---|---|---|---|---|---|
| **gene (shipped, λ=∞)** | ∞ | **0.68945** | 0.11237 | 0.79008 | **217** | **0.20299** |
| gene | 10 | 0.68602 | 0.11158 | 0.79422 | 200 | 0.19805 |
| gene | 3 | 0.67946 | 0.11037 | 0.80047 | 174 | 0.18946 |
| gene | 1 | 0.66825 | 0.10900 | 0.81217 | 137 | 0.17428 |
| gene | 0.3 | 0.65419 | 0.10824 | 0.82441 | 103 | 0.15793 |
| gene+target | ∞ | 0.64871 | 0.10734 | 0.84020 | 115 | 0.15174 |
| gene+target | 0.3 | 0.61389 | 0.10760 | 0.84784 | 54 | 0.12270 |
| target only | — | 0.64871 | 0.10734 | 0.84020 | 115 | 0.15174 |

RPE1 behaves identically: shipped 0.68237 / 488 calls, `gene λ=0.3` 0.65377 / 332, target-only
0.64215 / 295. Every row passes the gate and every row is worse on the objective.

**The failure is the estimator, not the idea, and the direction of the error says so.** Every
calibration improves MAE and DE-direction while degrading PDS, call count and DEG overlap —
monotonically in λ. `a = ⟨v,y⟩/⟨v,v⟩` is the scale that minimises *squared error*, and the
MSE-optimal amplitude sits **below** the shipped gain, which was chosen to maximise PDS under
a gate. So the head reliably undoes the inflation it was built to extend. Cauchy–Schwarz makes
this structural rather than incidental: `⟨v,y⟩/⟨v,v⟩ ≤ ‖y‖/‖v‖`, so a regression fit can only
ever shrink relative to a norm match. A least-squares magnitude head is the wrong object for a
metric set that rewards dispersion.

This is reported as a negative result rather than dropped, and the nested design is the reason
it is legible: because `λ = ∞` *is* the shipped model, "the head loses" and "the head was
mis-specified" are the same statement, with no ambiguity about whether the comparison was fair.

### 1.6 Replication across split seeds

One split is one split. The configuration selected on seed 20261218's validation partition
was **frozen** and applied, without re-tuning, to four further split seeds. Re-tuning per
seed would make each seed its own selection run and the replication meaningless.

| Split seed | K562 single-line | K562 transfer | gain | RPE1 single-line | RPE1 transfer | gain |
|---|---:|---:|---:|---:|---:|---:|
| 20261218 | 0.5945 | 0.6502 | +0.0558 | 0.5964 | 0.6504 | +0.0540 |
| 9137 | 0.6026 | 0.6552 | +0.0526 | 0.5846 | 0.6383 | +0.0537 |
| 777 | 0.5985 | 0.6399 | +0.0414 | 0.5758 | 0.6339 | +0.0581 |
| 31337 | 0.5862 | 0.6326 | +0.0464 | 0.5904 | 0.6336 | +0.0433 |
| 101 | 0.5780 | 0.6495 | +0.0714 | 0.5918 | 0.6376 | +0.0459 |
| **mean ± sd** | | | **+0.0535 ± 0.0115** | | | **+0.0510 ± 0.0062** |

| | K562 | RPE1 |
|---|---:|---:|
| Seeds with a positive gain | **5 / 5** | **5 / 5** |
| Seeds beating Perturbation-Mean on PDS **and** MAE **and** DES | **5 / 5** | **5 / 5** |
| Seeds beating Ridge-Linear on PDS **and** MAE **and** DES | **5 / 5** | **5 / 5** |
| MAE as a fraction of Perturbation-Mean's, range over seeds | 0.912–0.943 | 0.921–0.929 |

The gain is not a property of one partition, and it never comes at the cost of either
fidelity metric on any seed. Full per-seed metrics in `outputs/stage1_seeds.json`.

### 1.7 Shared versus cell-line-specific — the decomposition

The prediction is two named terms, so the split the Virtual Cell Challenge 2026 organisers
called out as unsolved is measurable rather than entangled:

| | K562 | RPE1 |
|---|---:|---:|
| Mean share of predicted shift carried by the paired screen | 0.393 | 0.348 |
| …restricted to measurable targets | 0.404 | 0.367 |
| PDS L1, shared component alone | 0.52483 | 0.51997 |
| PDS L1, context-specific component alone | 0.61888 | 0.62693 |
| PDS L1, both | **0.65023** | **0.65039** |

Neither component is sufficient and they are not redundant: the transferred component is
barely above chance alone, the context-specific component carries most of the ranking, and
together they beat either. Per-gene calibration keeps the transferred term honest — the
fitted coefficients are small (mean |beta| 0.055 K562 / 0.107 RPE1) and positive for only
78.6% / 77.1% of readouts, i.e. the method learns *where* the donor transfers rather than
assuming it does.

---

## 2. Stage 2 — the 10-round acquisition loop

**Protocol.** Pool = `train` only (626 candidates after the 300 seed labels). Curve scored
on `dev`, the same panel for every policy and seed. 10 rounds x 20 = 200 acquisitions,
ALC-AUC integrated over rounds 1-10 with round 0 (the common start) excluded. Three
**starting subsets**, five Uniform-Random seeds at each, because a deterministic policy
varied only by acquisition RNG reports sd = 0 and overstates its own significance. Every
margin below is stated against the random-seed sd **at its own start**. The Stage 1 kernel
weights are inherited frozen and never re-tuned inside the loop.

### 2.1 Why a measurability correction is the right lever

| | K562 | RPE1 |
|---|---:|---:|
| Targets below the control noise floor | **53.5%** | 34.4% |
| Spearman, donor effect size vs recipient effect size | +0.632 | +0.634 |
| **AUC, donor effect size predicts recipient measurability** | **0.826** | **0.802** |
| Measurable fraction of a random batch | 0.465 | 0.665 |
| Measurable fraction, top 200 by donor effect size | **0.870** | **0.975** |
| Measurable fraction, bottom 200 by donor effect size | 0.095 | 0.285 |

About half of every random K562 batch buys a row whose response cannot be read above the
control noise floor. The paired screen predicts which rows those are at AUC 0.83, without
reading a single label.

### 2.2 Δ ALC-AUC against Uniform Random

**K562.** Random mean / sd per start: 0.62950 / 0.00095 (seed 20261218), 0.63483 / 0.00186
(9137), 0.63132 / 0.00301 (777).

| Policy | 20261218 | 9137 | 777 | mean Δ | starts clearing the band | batch measurable |
|---|---:|---:|---:|---:|:---:|---:|
| **`donor_strength`** (ablation) | **+0.01193** (12.5sd) | **+0.00886** (4.8sd) | **+0.00992** (3.3sd) | **+0.01024** | **3 / 3** | 0.853 |
| **`effect_weighted`** (primary) | **+0.00956** (10.0sd) | **+0.00695** (3.8sd) | **+0.00767** (2.5sd) | **+0.00806** | **3 / 3** | 0.733 |
| `magnitude` (ablation) | +0.00994 (10.4sd) | +0.00381 (2.1sd) | +0.00740 (2.5sd) | +0.00705 | **3 / 3** | 0.812 |
| `donor_typiclust` | +0.00164 (1.7sd) | +0.00070 | +0.00212 | +0.00149 | 1 / 3 | 0.563 |
| `typiclust` | −0.00044 | −0.00132 | +0.00019 | −0.00052 | 0 / 3 | 0.485 |
| `uncertainty` | −0.00128 | −0.00098 | −0.00203 | −0.00143 | 0 / 3 | 0.535 |
| `diversity` (k-centre) | +0.00095 | −0.00329 | −0.00218 | −0.00151 | 0 / 3 | 0.430 |
| `random` (5 seeds/start) | baseline | baseline | baseline | — | — | 0.454–0.484 |

**The Stage 2 gate passes on K562**, which is the cell line where the comparison entry's
corrected protocol found *no* policy clearing the random spread at either start. The
primary policy clears it at all three starting subsets, with a margin 2.5–10× the random
sd.

**RPE1.** Random mean / sd per start: 0.62385 / 0.00154 (20261218), 0.62757 / 0.00158
(9137), 0.62593 / 0.00287 (777). Same pool construction, same 10×20 schedule, same frozen
Stage 1 weights — only the recipient line and its donor change (K562 becomes the donor).

| Policy | 20261218 | 9137 | 777 | mean Δ | starts clearing the band | batch measurable |
|---|---:|---:|---:|---:|:---:|---:|
| **`donor_strength`** (ablation) | **+0.01160** (7.5sd) | **+0.00907** (5.7sd) | **+0.01097** (3.8sd) | **+0.01055** | **3 / 3** | 0.960 |
| `magnitude` (ablation) | +0.01043 (6.8sd) | +0.00356 (2.2sd) | +0.00731 (2.5sd) | +0.00710 | **3 / 3** | 0.840 |
| **`effect_weighted`** (primary) | **+0.00375** (2.4sd) | **+0.00575** (3.6sd) | **+0.00702** (2.4sd) | **+0.00551** | **3 / 3** | 0.790 |
| `donor_typiclust` | +0.00540 (3.5sd) | +0.00185 | +0.00231 | +0.00319 | 1 / 3 | 0.742 |
| `typiclust` | +0.00573 (3.7sd) | +0.00141 | −0.00200 | +0.00171 | 1 / 3 | 0.700 |
| `uncertainty` | +0.00106 | +0.00206 | +0.00110 | +0.00141 | 1 / 3 | 0.825 |
| `diversity` (k-centre) | −0.00293 | −0.00261 | −0.00323 | −0.00292 | 0 / 3 | 0.597 |
| `random` (5 seeds/start) | baseline | baseline | baseline | — | — | 0.679 |

**The gate passes on both cell lines, and the ordering replicates.** `donor_strength` is
first on both, at +0.01024 and +0.01055 — margins that agree to within 3% of each other
across two different recipient panels, two different donors and two very different null
fractions. `effect_weighted` and `magnitude` clear at 3/3 on both. `diversity` is negative
on both. That is the result the three starting subsets per line were there to support.

### 2.3 Four findings, two of them negative

**(a) Uncertainty sampling does not beat random at this budget.** On K562 it is *negative*
at all three starts (−0.00143). On RPE1 it is weakly positive (+0.00141) but clears the band
at only 1 of 3 starts and at **0 of 3** on the measurable panel — inside the noise, not a
win. At 200 acquisitions from a 926-row pool this is the low-budget regime of Hacohen et al.
(ICML 2022), where querying uncertain points is *expected* to lose. It is measured here on
genuine GP posterior variance, not a magnitude proxy — a test asserts that signal is
uncorrelated with effect size, so the result is not an artefact of the contrast being
rigged. The sign difference between lines is worth stating plainly: the claim this supports
is "does not clear random", which holds on both, and **not** "is harmful", which holds only
on K562.

**(b) TypiClust does not win either, contra the same theory.** The low-budget strategy the
phase transition endorses sits at −0.00052 on K562 (0/3 starts) and +0.00171 on RPE1 (1/3),
as does k-centre `diversity`, negative on both lines. So the prediction that typicality
beats uncertainty at low budget **does not hold on either cell line** — both families are at
random. The honest reading: on this problem the binding constraint is not *which region of
representation space* you sample. Changing only the representation does move it in the right
direction — `donor_typiclust` is the same algorithm in the paired screen's response space and
beats plain `typiclust` on both lines (−0.00052 → +0.00149 on K562, +0.00171 → +0.00319 on
RPE1) — but on neither does it clear the band at more than 1 of 3 starts.

**(c) Restricting the panel to measurable targets widens every K562 margin — and barely
moves RPE1's, which is the sharper version of the same result.** Rescoring the identical
runs on only the dev targets that clear the control noise floor (143 of 309 on K562, 238 of
359 on RPE1):

| Policy | K562 full | K562 measurable | clears | RPE1 full | RPE1 measurable | clears |
|---|---:|---:|:---:|---:|---:|:---:|
| `donor_strength` | +0.01024 | **+0.01613** | 3 / 3 | +0.01055 | +0.01136 | 3 / 3 |
| `magnitude` | +0.00705 | +0.01054 | 3 / 3 | +0.00710 | +0.00825 | 3 / 3 |
| `effect_weighted` | +0.00806 | **+0.01458** | 3 / 3 | +0.00551 | +0.00634 | 3 / 3 |
| `donor_typiclust` | +0.00149 | +0.00357 | 2 / 3 | +0.00319 | +0.00444 | 2 / 3 |
| `uncertainty` | −0.00143 | **+0.00357** | 2 / 3 | +0.00141 | +0.00098 | 0 / 3 |
| `diversity` | −0.00151 | **+0.00241** | 1 / 3 | −0.00292 | −0.00378 | 0 / 3 |
| `typiclust` | −0.00052 | +0.00123 | 0 / 3 | +0.00171 | +0.00203 | 1 / 3 |

On K562 every margin grows — about 1.6× for `donor_strength` — and `uncertainty` and
`diversity` flip from negative to positive. On RPE1 the same rescoring moves
`donor_strength` by only 1.08×, and `uncertainty` does not flip.

That contrast is the mechanism, stated quantitatively. The size of the correction tracks how
much of the panel is noise: K562 is 53.5% below the floor and a random batch there is 0.470
measurable; RPE1 is 34.4% below and a random batch is 0.679 measurable. Where there is
little noise to average over, averaging over it costs little. This was the pre-stated
falsification test for the null-fraction diagnosis — had the K562 margins been unchanged, or
had RPE1 widened just as much, the mechanism would have been wrong and only the
budget-regime explanation would survive. **Half the K562 evaluation panel is noise, and
averaging over it was masking real policy differences.**

**(d) No crossover by round 10.** Per-round *marginal* gain, summed:

| | rounds 1–5 | rounds 6–10 |
|---|---:|---:|
| `donor_strength` | +0.0155 | +0.0093 |
| `magnitude` | +0.0149 | +0.0060 |
| `effect_weighted` | +0.0148 | +0.0060 |
| `donor_typiclust` | +0.0092 | +0.0041 |
| `random` | +0.0068 | +0.0037 |
| `typiclust` | +0.0062 | +0.0047 |
| `uncertainty` | +0.0046 | +0.0045 |

`uncertainty`'s increment does *not* overtake the coverage policies by round 10 — it is the
only policy whose per-round gain is essentially flat, and it never catches up. So **200
acquisitions is below the crossover for this problem**, which is the finding the experiment
plan committed to reporting if the crossover failed to appear.

On RPE1 there is a hint that the crossover is beginning, and it should be reported rather
than buried. `uncertainty` gains +0.0078 over rounds 1–5 and +0.0089 over rounds 6–10 — the
only policy whose second half is *larger* than its first, and second only to
`donor_strength` (+0.0121) in the late half, against random's +0.0061. It still ends inside
the band overall. The reading that fits both lines: the budget phase transition is a real
effect that this schedule approaches but does not reach, and 200 acquisitions on RPE1 is
closer to its edge than 200 on K562. A 20-round extension would test that directly and was
not run.

### 2.4 The ablation: which half of the policy does the work

`donor_strength` is `effect_weighted` with the coverage term removed — pure ranking by
predicted measurability. It is better on **both** cell lines:

| | `donor_strength` | `effect_weighted` | coverage term's contribution |
|---|---:|---:|---:|
| K562 | +0.01024 | +0.00806 | **−0.00218** |
| RPE1 | +0.01055 | +0.00551 | **−0.00504** |

The RPE1 arm was run to find out whether the coverage term earns its keep where the null
fraction is already low. **It does not — it costs more there, not less.** So the honest
report is a negative result about my own primary policy: the measurability prior is the
entire active ingredient, and the coverage multiplication is dilution on both lines.

I am leaving `effect_weighted` as the declared primary rather than swapping in the ablation
that beat it, because it was declared before the runs and `donor_strength` was the control.
Promoting a control to primary after seeing the numbers is selection on the test set, and
the whole point of fixing three starting subsets in advance was to not do that. Both rows
are in the table at equal weight and `donor_strength` is reported as the better policy; what
is withheld is only the relabelling. A follow-up entry should declare `donor_strength`
primary from the start and re-run.

### 2.5 Against the comparison entry's own active-learning benchmark

The comparison entry ran its own corrected 10-round benchmark (Phase 2.6: 4 starting
subsets, 5 random seeds each, `outputs/phase26/run_20261218T085512Z`). Its margins over
Uniform Random, read from its own `summary.json`:

| | their best policy on this line | mean Δ PDS-AUC | starts positive | this entry's primary | mean Δ PDS-AUC | starts clearing the band |
|---|---|---:|:---:|---|---:|:---:|
| K562 | `hybrid` | +0.00252 | 4 / 4 | `effect_weighted` | **+0.00806** | **3 / 3** |
| K562 | `variance_reduction` (their declared primary) | −0.00226 | 2 / 4 | `donor_strength` (ablation) | **+0.01024** | **3 / 3** |

On K562 the margin here is about **3.2× their best policy's** and about **4× their declared
primary's**, which is negative.

Two caveats on reading that comparison, both of which cut against overstating it. **(i)** The
absolute ALC-AUC levels are not comparable — their random baseline sits at PDS-AUC 0.6028
and this one at 0.6295–0.6348, because the underlying predictor differs. Only the *margin
over random* is comparable, which is what the rubric asks for and what the table reports.
**(ii)** Their protocol used four starting subsets to this one's three, and "starts positive"
is a weaker statement than "starts clearing the random band" — a margin can be positive and
still be inside the noise. The columns are labelled as what each actually measured and are
not pooled.

On RPE1 — the arm where their approach does work (`coverage` +0.00433 at 4/4,
`variance_reduction` +0.00428 at 3/4) — the comparison is closer but still favours this
entry:

| RPE1 | their best (`coverage`) | this entry's primary | this entry's best (ablation) |
|---|---:|---:|---:|
| mean Δ PDS-AUC | +0.00433 | +0.00551 | **+0.01055** |
| starts | 4 / 4 positive | 3 / 3 clearing the band | 3 / 3 clearing the band |

So the margin here is about 1.3× their best on RPE1 and 2.4× on the ablation, against 3.2×
and 4× on K562. **The gap is widest exactly where their method fails and narrowest where it
works**, which is what a measurability correction should do: its value is a function of how
much of the panel is unreadable (53.5% on K562, 34.4% on RPE1), and §2.3(c) measures that
dependence directly. Caveats (i) and (ii) above apply to this table too.

### 2.6 What this does and does not isolate

The ladder isolates the paired screen cleanly in one direction: **no policy that ignores
the paired screen clears the band on either line.** `uncertainty`, `typiclust` and
`diversity` clear at 0/3, 0/3 and 0/3 on K562 and at 1/3, 1/3 and 0/3 on RPE1 — never the
3/3 that every donor-informed policy reaches. And the one algorithm run in *both*
representations improves when it is given the donor space, on both lines (`typiclust`
−0.00052 → `donor_typiclust` +0.00149 on K562; +0.00171 → +0.00319 on RPE1), which holds
the algorithm fixed and varies only the space it clusters in.

The `magnitude` ablation on its own does **not** separate "effect-size seeking" from
"paired screen": it ranks by the model's own predicted magnitude, and that model is itself
donor-informed, so it corroborates the mechanism rather than controlling for it. So the
control was run.

### 2.7 The donor-free control — is the paired screen necessary, or just effect size?

`scripts/04_stage2_loop.py --donor-free` blanks the prior (`prior_audit.blanked: true`) and
switches the predictor to `KernelWeights(response=0.8, donor=0.0, name=1.0, alpha=0.5,
centering=0.0)` — the published single-line comparison model, symbol-prefix block kept, the
paired screen and the transfer anchor the only things removed. Same three starting subsets,
same oracle, same policies. `scripts/09_donorfree_control.py` asserts all three flags before
it reports (`outputs/donorfree_control.json`).

| K562 | donor-informed | donor-free |
|---|---:|---:|
| Uniform Random ALC-AUC (mean over starts) | 0.63188 | 0.57739 |
| `magnitude` mean Δ vs random | **+0.00705** | **+0.00001** |
| `magnitude` starts clearing the random band | **3 / 3** | 1 / 3 |
| `magnitude` fraction of acquired batch above the noise floor | **0.812** | 0.552 |
| `uncertainty` mean Δ vs random | −0.00143 | −0.00056 |

Two things come out of this.

**The level gain is +0.0545**, which is the Stage 1 PDS-L1 gain (+0.0535 ± 0.0115 over five
split seeds, §1.6) carried through all ten rounds rather than decaying as labels arrive. The
paired screen is not a cold-start trick.

**Effect-size seeking stops working when the paired screen is removed.** Donor-free
`magnitude` lands at +0.00001 — not harmful, simply nothing, and inside the random band on
two of three starts. The reason is the last row: a single-line model cannot tell in advance
which perturbations will clear the noise floor. It picks 0.552 measurable against random's
~0.47; the donor-informed model picks 0.812. That gap is the mechanism, and without it the
correction has nothing to act on.

So the Stage 2 contribution should be stated narrowly and exactly: **not** that
effect-size-weighted acquisition is new — Robinson et al. (2024) formulated the
probability-of-measurement correction, and DiscoBAX and Pool-of-Hypotheses are prior art for
effect-aware batch selection — but that **on this problem the correction was inert until a
paired screen supplied the non-response predictor it needs** (AUC 0.826 for predicting which
K562 perturbations clear the control-null floor, §2.1), and that predictor was sitting in an
approved, already-downloaded file.

One caveat, stated rather than glossed: the donor-free arm ran **three random seeds per
start** against the main arm's five, so its per-start standard deviations (0.00126–0.00196)
rest on fewer runs. It was scoped that way to fit the CPU budget. The random band it is
compared against is its own, computed from the same three seeds, so the clears-the-band test
is internally consistent; the comparison that would be strengthened by more seeds is the
cross-arm one, and the cross-arm claim made here is the level difference (0.0545), which is
forty times either arm's seed noise.

### 2.8 Where does the paired screen have to live — the predictor, or the policy?

§2.7 removed the paired screen from everywhere at once, so it could not say *which half*
needed it. `--model-single` splits that: the predictor becomes the published single-line
model (donor kernel 0, centering 0) while the **acquisition policy keeps the paired
screen**. `scripts/11_three_way_decomposition.py` asserts each arm's flags before reporting.

| arm | predictor | policy | K562 Δ | clears | RPE1 Δ | clears | batch measurable |
|---|---|---|---:|:---:|---:|:---:|---:|
| full | donor | `donor_strength` | +0.01024 | 3/3 | +0.01054 | 3/3 | 0.853 / 0.960 |
| **model-single** | **single-line** | `donor_strength` | **+0.00903** | **3/3** | **+0.00892** | **3/3** | 0.853 / 0.960 |
| donor-free | single-line | `magnitude` | +0.00001 | 1/3 | −0.00091 | 1/3 | 0.552 / 0.747 |

**85–88% of the acquisition gain survives removing the paired screen from the predictor
entirely.** The two effects separate cleanly and additively:

* **Level** — the paired screen in the *predictor* is worth **+0.0545 (K562) / +0.0572
  (RPE1)** of ALC-AUC, flat across all ten rounds. This is the Stage 1 gain (§1.6) carried
  through, not a cold-start effect.
* **Slope** — the paired screen in the *policy* is worth **+0.0090 / +0.0089** over Uniform
  Random, **and it does not need a donor-informed predictor to deliver it.**

The mediator is visible in the last column and is identical across the first two arms
(0.853 and 0.960), because `donor_strength` ranks on the prior and never consults the
model. Strip the prior from the policy as well and it collapses to 0.552 / 0.747, and the
gain goes with it.

An implementation check falls out for free: on K562 the `magnitude` and `random` rows of the
model-single and donor-free arms are *bit-identical* (+0.00001, sd-multiples
[−1.1, 1.8, −0.4], batch 0.552). That is required, not lucky — `magnitude` reads only the
predictor's output and both arms share the same single-line predictor, so the arms can only
differ where the policy consults the prior. They do.

**Consequence for the claim.** The contribution is an **experiment-selection** method, not a
modelling requirement. Any team's predictor, unchanged, plus a paired screen in the
acquisition function, recovers ~86% of the gain reported here. That is a materially more
portable claim than the one §2.7 alone supports, and it is the one this entry makes.

### 2.9 Can the recipient line predict its own measurability? No.

If the recipient line could tell, label-free, which of its own knockdowns will clear the
noise floor, the paired screen would be a convenience rather than a requirement. It has one
plausible internal signal: how far a gene swings *as a readout* when other genes are knocked
down. A hub gene — ribosome, proteasome, spliceosome — swings hard across many
perturbations, and the hypothesis is that knocking such a gene down also produces a large
response. It is computed from labelled rows only (`stats[:, 1]`, the readout-column standard
deviation), needs no donor, and each target's own entry against its own row is already
blanked.

| Predicting "clears the control noise floor" | K562 AUC | RPE1 AUC | Spearman vs true effect size |
|---|---:|---:|---|
| **Donor strength** (paired screen) | **0.797** | **0.730** | +0.599 / +0.485 |
| Within-line readout volatility | 0.555 | 0.607 | +0.129 / +0.203 |
| Within-line max deviation | 0.589 | 0.581 | — |

Run as a policy through the identical 10-round loop (`--donor-free --policies volatility`):

| | Δ ALC-AUC | clears | per-start sd-multiples | batch measurable |
|---|---:|:---:|---|---:|
| K562 `volatility` | **−0.00064** | **0/3** | [−1.0, 0.1, −0.4] | 0.565 |
| RPE1 `volatility` | +0.00246 | 2/3 | [15.9, 1.3, **−1.6**] | 0.740 |
| *(K562 `donor_strength`, for scale)* | +0.01024 | 3/3 | [12.5, 4.8, 3.3] | 0.853 |

**The within-line substitute fails on K562 outright and is unstable on RPE1** — positive on
two starts, 1.6 sd *negative* on the third. It clears 3/3 on neither line.

The pattern is the point, and it is not a coincidence: **the within-line signal is weakest
exactly where the problem is hardest.** K562 is 53.5% unmeasurable and volatility is at
chance there (AUC 0.555); RPE1 is 34.4% unmeasurable and volatility is weakly informative
(0.607). Where a measurability correction would be worth the most, a cell line has the least
ability to supply it for itself. Only a second cell line can.

That is the sharpest statement of this entry's finding, and it is a negative result about a
method we would have preferred to work — a donor-free policy would have been strictly more
convenient to deploy.

---

## 3. Uncertainty calibration

Fitted on `calib`, scored on `dev`. Three numbers per estimator, because per-target absolute
error here is dominated by effect size and an estimator can score well on `rho_mae` while
knowing nothing about reliability.

### K562

| Estimator | rho vs MAE ↑ | rho vs effect size | rho vs **normalised** error |
|---|---:|---:|---:|
| **`estimated_mae`** (fitted head) | **+0.3906** | +0.4903 | −0.4324 |
| **`estimated_relative_error`** (fitted head) | −0.2505 | −0.4445 | **+0.4693** |
| `donor_strength` | +0.4299 | +0.5993 | −0.5259 |
| `predicted_magnitude` | +0.3608 | +0.5684 | −0.5524 |
| `noise_adjusted` | +0.3598 | +0.5665 | −0.5498 |
| `distance` from labelled set | −0.1013 | −0.1928 | +0.1464 |

### RPE1

| Estimator | rho vs MAE ↑ | rho vs effect size | rho vs **normalised** error |
|---|---:|---:|---:|
| **`estimated_mae`** (fitted head) | **+0.4037** | +0.5272 | −0.4948 |
| **`estimated_relative_error`** (fitted head) | −0.3299 | −0.5042 | **+0.5158** |
| `donor_strength` | +0.3151 | +0.4853 | −0.4907 |
| `predicted_magnitude` | +0.1487 | +0.3714 | −0.4553 |
| `distance` from labelled set | −0.2230 | −0.2814 | +0.2588 |

Three findings, two of them negative:

1. **`estimated_mae` reaches rho +0.391 / +0.404**, above the +0.274 the comparison entry
   reports for the same quantity.
2. **Most of that is effect-size re-discovery.** `rho_normalised` is −0.43 / −0.49: once
   error is divided by response size the correlation *inverts*. Loud perturbations have
   larger absolute error but are **relatively better** predicted. A single rho hides this.
3. **`distance` is negatively correlated with error** — the "far from training data = less
   reliable" intuition is backwards on this dataset. That is now the third independent
   measurement of this, after −0.227 and −0.258 from two other pipelines.

So a second head is fitted directly on error-per-unit-response and reaches
`rho_normalised` **+0.469 / +0.516**. That is the quantity a biologist triaging a shortlist
needs, and the dashboard shows the two bands side by side *because they disagree*.

### Reliability bands, K562 (what the UI is allowed to show)

| Band | n | mean estimated MAE | mean actual MAE | mean effect norm |
|---|---:|---:|---:|---:|
| low | 103 | 0.08142 | 0.09153 | 11.374 |
| medium | 103 | 0.09765 | 0.10604 | 13.576 |
| high | 103 | 0.12529 | 0.11600 | 17.812 |

Monotone in the right direction, and deliberately coarse. Both heads are named as
absolute-error estimates that include measurement noise, not epistemic guarantees, and
neither gates any decision anywhere in the system.

---

## 4. Reproducibility and leakage

29 checks in `tests/test_vcnext.py`, all passing. The load-bearing ones:

* **The prior cannot read recipient labels.** Rebuilding it after permuting *every* recipient
  label yields a bit-identical prior. It is a function of the donor file and the identifier
  join alone.
* **The self-knockdown coordinate is zeroed** in the aligned donor profile, so the dip PDS
  excludes cannot enter a feature.
* **With no donor coverage the model reduces to the single-line model exactly** (max |diff|
  0.0), which is why a transfer orphan degrades rather than breaks.
* **The acquisition pool is disjoint from dev, val, calib and final**, asserted per run.
* **The oracle enforces its contract**: out-of-pool, duplicate, already-revealed and
  wrong-size batch requests all raise rather than silently succeed.
* **PDS uses the 1/(N−1) denominator**, asserted by checking per-perturbation scores are
  multiples of 1/24 at N=25.
* **GP posterior variance** matches a brute-force rebuild of the kernel per query to 4e−07,
  and is uncorrelated with effect size — so `uncertainty` is not a disguised effect-size
  policy.
* Prior caches are keyed by **both** files' fingerprints and the rank, so a stale archive
  misses rather than loading the wrong alignment.

Split seed and model seed are separate arguments everywhere. `final` has not been read.

---

## 5. Evaluator compatibility — stated, not worked around

**`cell-eval2` v0.22.0 cannot score this dataset.** Verified by running it:

```
File ".../cell_eval2/norm.py", line 479, in validate_input_type
    raise ValueError("data contains negative values; expected non-negative")
ValueError: data contains negative values; expected non-negative
```

`--input-type` accepts only `counts|lognorm`; this `.X` is 48.5% negative, because it is
already a z-normalised shift against non-targeting controls. And with counts and one row
per perturbation:

```
File ".../scanpy/tools/_rank_genes_groups.py", line 361, in _select_groups
ValueError: Could not calculate statistics for groups GENE24, GENE14, ...
since they only contain one sample.
```

Its differential expression needs ≥ 2 rows per perturbation for scanpy's Wilcoxon test,
which pseudobulk with replicates already collapsed cannot supply. The handbook
simultaneously approves pseudobulk over 2,000 HVGs *and* names `cell-eval2` as the official
scorer; those two are in tension, and this is a property of the approved data, not a
shortcoming of the entry.

Consequently:

* **PDS** is a reimplementation of cell-eval2's stated formula with the 1/(N−1)
  denominator, mid-ranks for ties and panel-wide target exclusion. Checked against
  cell-eval2 on count data it *does* accept: **Spearman 0.76 per perturbation**, means
  within 0.012, **not identical**. Reported as a faithful reimplementation with measured
  agreement, never as equivalent.
* **DES\*** and **Δ-Pearson\*** are local surrogates on a control-based empirical null
  (109 K562 / 130 RPE1 non-targeting rows, BH-FDR ≤ 0.05), not the organiser's per-cell
  Wilcoxon. Starred everywhere they appear.
* `pds_l1` is reported as PDS. The `vcc2026` profile's `pds_cosine` is a different metric;
  both are given, labelled.

---

## 5.5 Running inside the comparison entry's own dashboard

The comparison entry ships a React dashboard over a FastAPI adapter (`backend/app.py`) whose
Stage 1 model list is built by `virtualcell.inference.ModelRegistry`. This project's model is
selectable there, and **nothing in that repository was edited** -- the only command run inside
it all session was `git pull --ff-only`, and its working tree was verified clean before and
after.

`src/vcnext/integration/peer_app.py` rebinds three things in THIS process, before their app is
imported:

1. **The archive path.** Their `data/` is empty in this checkout (the `.h5ad` files are
   git-ignored) while the archives live in this project's `data/`. Their `load_dataset`
   already takes a `root`, but their services call it as `load_dataset(line, root=self.root)`
   and that same root must keep pointing at their tree for `configs/inference.json` and
   `checkpoints/`. Only the archive lookup is redirected.
2. **The registry, by SUBCLASS rather than patch.** `VcnextRegistry.load` intercepts the one
   name `vcnext` and returns the `PredictorAdapter` that `vcnext.serve` already builds; every
   other name falls through to `super()` untouched. Their two load-time guards -- dataset
   fingerprint and `order_sha256` panel order -- are re-applied rather than skipped. No new
   adapter *kind* is needed, because `serve.py` was written against their own documented
   wrapper from the start.
3. **The adapter's file preconditions.** Their `require(line, checkpoint=name not in ("mean",
   "ridge"))` demands a phase30 checkpoint for every model outside that hard-coded pair. A
   thread-local extends the allowlist, so their worker threads stay safe and a genuine phase30
   failure still reports honestly.

**Independent confirmation.** Their `/api/prediction/evaluate`, scoring this model on the K562
development partition against their own mandatory baselines, returns exactly the figures this
report states from a separate harness:

| via their endpoint | vcnext @1.4 | Perturbation-Mean | Ridge-Linear |
|---|---|---|---|
| pds_l1 | 0.69781 | 0.50000 | 0.53787 |
| pds_cosine | 0.79535 | 0.50000 | 0.56672 |
| mae | 0.10863 | 0.11260 | 0.11298 |
| des_overlap_proxy | 0.20299 | 0.00000 | 0.02056 |
| dispersion_ratio | 2.368 | ~0 | 1.041 |
| mean_pred_calls | 216.6 | 0.0 | 25.8 |

That is their code computing this model's score, not this project's code, and it agrees to
every digit reported in §1.5b.

**Three limitations, stated rather than worked around.**

* The **Stage 2 Lab cannot run this model.** Its picker reads `simulation.protocol.MODELS`, a
  different surface from the registry, and the simulation service would have to know how to
  refit this model every round. That is an integration, not a rebind, and it was not done. The
  Prediction Explorer, Uncertainty and Evaluation pages read the registry-driven
  `prediction_models` list, which is why those work.
* **Their phase30 cannot load in this checkout at all**: `checkpoints/phase30/{line}/model.pt`
  is git-ignored and absent, so their own default model returns 503 and the dashboard opens on
  an error. That is a property of the checkout, not a defect in their code, and no number from
  a failed load is reported anywhere here.
* The dropdown shows a bare `vcnext` because their `modelLabel()` has no entry for it.
  Cosmetic, and fixing it would mean editing their file.

## 6. Live stage

`POST /api/oracle` mints a blind split from a seed the judge chooses — a different seed, or
the other cell line — and asserts leakage-freeness before returning. `POST /api/runs` then
executes a full 10-round loop against that oracle as a background job, streaming rounds to
the dashboard. Verified on a never-previously-used seed (RPE1, 31337): the oracle was minted
in milliseconds and the loop ran against it. Both archives stay resident and the donor
priors are cached, so a restart is under a second.

`GET /api/benchmark` serves the pre-computed 3-start × 5-seed table off disk and the
dashboard renders it as panel 6, labelled **offline** in the endpoint payload, the panel
heading and the body text. It exists so the page is not blank before a live run finishes;
it is never mixed into the live chart, and the two are produced by different code paths.
