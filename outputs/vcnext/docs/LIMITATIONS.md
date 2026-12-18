# Limitations — read before quoting any number

Listed in descending order of how much they should change your reading.

## 1. The paired-screen prior is the whole of the Stage 1 gain

On RPE1's dev panel, 69 of 359 targets were never screened in K562. On those:

| | with a donor row (290) | transfer orphan (69) |
|---|---|---|
| single-line kernel, PDS-L1 | 0.5485 | 0.4985 |
| transfer model, PDS-L1 | **0.6791** | **0.5004** |

The transfer model is at **chance** on orphans. It does not break there — a test asserts it
reduces exactly to the single-line model — but it adds nothing. The headline numbers are
averages over a panel that is 86–100% donor-covered, and a deployment on a gene library
with poor cross-line overlap would see much less. This is reported as a stratum rather than
averaged away because it is the single most load-bearing caveat in this work.

It also means the method is not a general advance in perturbation modelling. It is an
advance in *using the data that is already on disk*, and it needs a paired screen.

## 1b. Part of the cross-line signal is shared library design, not only shared biology

The donor screen predicts recipient effect size at Spearman +0.63 and recipient
measurability at AUC 0.83. Some of that is genuinely shared biology — a ribosomal subunit
is consequential in both cell lines. But both libraries were *selected* for essentiality,
and a 2026 analysis of pooled-screen reproducibility (arXiv:2610.32962) notes that the K562
essential-gene library contains unexpressed targets chosen because their sgRNAs affected
growth, most likely by acting on a neighbouring gene's promoter, with that structure
recurring in 85% of cases across two independent K562 screens. So a shared selection
criterion contributes to the correlation alongside shared biology, and these two cannot be
separated with the data here. The practical consequence: the measurability prior should be
expected to transfer less well to a library assembled on different criteria, and the AUC
0.83 figure should not be read as a general property of cross-cell-line transfer.

## 2. The dev panel has been looked at repeatedly

`dev` has now been scored many times across the Stage 1 ladder, the centering grid, the
Stage 2 curves and the uncertainty analysis. Selection was confined to `val` (Stage 1
configuration) and `calib` (the risk heads), and `final` has never been read — but a
development panel examined this often is not an unbiased estimate of blind-split
performance. The one honest use left for `final` is a single scoring pass of one frozen
configuration, and that pass has deliberately not been spent.

## 3. Metric surrogates, with their measured agreement

`cell-eval2` **cannot score this dataset**, verified by running it (v0.22.0): it rejects
negative values outright (`ValueError: data contains negative values; expected
non-negative`, and `--input-type` accepts only `counts|lognorm`, while this `.X` is 48.5%
negative), and its differential expression needs ≥ 2 rows per perturbation for scanpy's
Wilcoxon test, which pseudobulk with replicates already collapsed cannot provide
(`ValueError: Could not calculate statistics for groups ... since they only contain one
sample`). The handbook simultaneously approves pseudobulk over 2,000 HVGs and names
`cell-eval2` as the official scorer; those two are in tension, and the approved data
cannot be scored by the named tool.

So PDS here is a reimplementation of cell-eval2's stated formula, with the correct
1/(N−1) denominator (asserted in the tests). An independent check against cell-eval2 on
count data it *will* accept agreed at **Spearman 0.76 per perturbation**, with means within
0.012, but was **not identical** even with the right denominator. A local PDS is a faithful
reimplementation with measured agreement, never an equivalent.

`DES` and `delta_pearson_degs` are local surrogates built on a control-based empirical
null (109 K562 / 130 RPE1 non-targeting rows) at BH-FDR ≤ 0.05, not the organiser's
per-cell Wilcoxon. Labelled as surrogates everywhere they appear.

## 4. Two knobs were selected on validation, and the gate costs real PDS

The centering coefficient and the donor kernel weight were chosen on `val` under a gate
requiring the configuration to beat Perturbation-Mean on MAE and DES **and** to sit within
0.5% of the best MAE in the grid. The ungated PDS argmax is roughly **0.04 PDS-L1 higher**.
That difference is not left on the table by accident: without the MAE tolerance the
selection walks up the centering axis and buys discrimination with response scaling, which
is the failure mode bioRxiv 10.64898/2026.10.20.760514v1 documents for L1-PDS. The ungated
pick is recorded in `outputs/stage1/stage1_report.json` so the size of that gap is
checkable rather than asserted.

## 5. The symbol-prefix kernel block is a spelling heuristic

A gene whose symbol shares a prefix with a training gene — gene families, numbered
paralogs — can be scored optimistically for reasons that are not biological. It is
reported with its weight, is zero in the headline configuration, and the `+name` rows in
the ladder show exactly what it adds (+0.018 PDS-L1 on K562). Any number quoted from a
`+name` row carries this caveat.

## 6. The acquisition schedule is fixed, where a better method learns it

`effect_weighted` uses a fixed exploration reserve (4 of 20) and a fixed exponent on the
measurability probability. TDAL (arXiv:2610.22122) learns the acquisition function online
by temporal-difference learning from a single screening trajectory; a fixed schedule is a
crude approximation of what it learns. It is cited, not implemented, and that is a
limitation rather than a design choice.

## 7. Statistical weight of the Stage 2 comparison

Margins are reported against the min-to-max spread of the Uniform Random seeds at the same
start, and across starting subsets rather than only acquisition seeds — deterministic
policies varied only by acquisition RNG report sd = 0 and overstate significance. With
three starting subsets the cross-start spread is **descriptive, not significant**. No
p-value is claimed and none should be inferred.

The donor-free control (EVAL_REPORT §2.7) is thinner still: **three random seeds per start
against the main arm's five**, scoped to the CPU budget. Its within-arm clears-the-band test
uses its own three-seed band and is internally consistent; the claim carried across arms is
the random-level difference (0.0545), which is large relative to either arm's seed noise
(0.0010–0.0030). The weaker cross-arm statement — that donor-free `magnitude` is *flat*
rather than *negative* — rests on 9 runs and should be read as "no detectable gain", not as
a measured zero.

## 8. Things not addressed at all

* Multi-gene combinatorial knockdowns.
* Any route back to absolute expression: `.X` is already a z-normalised shift against
  non-targeting controls, there is no baseline stored in these files, and nothing here
  should be read as predicting an expression level.
* Genuinely novel genes. Inference is transductive and index-based — a target must already
  be a row in the loaded panel. A gene that has never been screened in either line has
  neither a readout column nor a donor row, and this method has nothing to say about it.
* GO / STRING / ESM-2 / GenePT priors. The argument here is that a paired screen beats an
  annotation graph as a prior; that argument would be much stronger with the annotation
  graph actually run as a control, and it has not been.
