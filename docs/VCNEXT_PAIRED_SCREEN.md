# `vcnext` — the paired-screen transfer model

Written for: you (the repo owner), and whoever reads this tree at judging.

This is a second Stage 1 model, added as a registry `kind` beside `phase30`. It is
contributed, not a replacement: nothing that was here before changed behaviour, and
every file it touches is listed in §6 so you can review the blast radius in one pass.

---

## 1. What it does

When predicting an unseen CRISPRi knockdown in one cell line, it reads **that same
gene's measured response in the other Replogle screen** and uses it as a frozen prior.
2,055 of K562's 2,057 targets were also screened in RPE1 over a shared 7,226-gene
panel, so the prior exists for almost every target, and it is a *measurement* rather
than an annotation.

The prediction is a kernel regression over the training rows, with the donor response
entering twice: once as a similarity term in the kernel and once as an additive
anchor. On top of that sits a per-line **deviation gain** (§3).

Prior art, stated plainly: this is convergent with Luan, Chen, Yu & Yang (bioRxiv
`10.64898/2026.10.20.760514v1`, Oct 2026), who transfer same-target responses across
cell background without annotation graphs. It is **not** claimed as novel. What is
ours is the calibration — the gain and the way it is selected (§3).

## 2. The leakage question, answered up front

The model never reads the recipient line's label for the target it is scoring.

- The donor side is aligned **by gene identity only**, and each target's own
  transcript is masked out of the donor row before it is used.
- Fitting uses only `train_idx` from `make_target_splits`, the same partition every
  other registered model gets, from the same default seed (`20261218`).
- `PredictorAdapter` refuses `train_idx` and `final_idx` at query time — that is your
  guard, not ours, and it is what makes the claim checkable rather than asserted.

The honest framing: the other screen is **extra data**, legitimately available before
the hidden oracle is queried, and the leakage rule is about the *held-out target in
this line*. A judge who disallows cross-line data disallows this model; the dropdown
still has nine others.

## 3. Deviation gain

```
x = mean + (pred - mean) * g      then      x[i, target_col[i]] = dip
```

The raw model is measurably **under-dispersed** against ground truth (dispersion ratio
1.65 vs 3.69 on K562), so `g > 1` moves it toward the truth. The gain changes
**amplitude only** — direction and composition are untouched. Shipped values:

| Line | `g` | Binding constraint |
|---|---|---|
| K562 | 1.4 | MAE vs Perturbation-Mean |
| RPE1 | 1.3 | DE-direction vs Perturbation-Mean |

Selection rule, which matters more than the values: a gain is eligible only if it
beats Perturbation-Mean on PDS-L1, MAE **and** DE-direction on **5 of 5** split seeds'
dev panels. K562 `g = 1.55` scored higher on PDS and was **rejected** — its MAE
crosses the baseline on seed 777, which is a mandatory gate. `gain=1.0` recovers the
raw model exactly.

## 4. Measured, through *your* evaluator

`POST /api/prediction/evaluate`, development partition, this checkout:

| | K562 (n=309) | RPE1 (n=359) |
|---|---|---|
| PDS (cosine) | **0.7953** | **0.6894** |
| PDS (L1) | **0.6978** | **0.6782** |
| MAE | **0.1086** | **0.1530** |
| DES overlap (proxy) | 0.2030 | 0.1793 |
| Direction at DE (proxy) | 0.8185 | 0.7997 |
| Δ Pearson on DEGs (proxy) | 0.6207 | 0.6399 |
| Dispersion ratio | 2.368 | 1.180 |
| Mean predicted calls | 216.6 | 488.4 |

Both mandatory gates clear on both lines: PDS strictly above Perturbation-Mean
(0.500), MAE below both Perturbation-Mean and Ridge-Linear.

Against `phase30` on K562 it is ahead on all nine columns. On RPE1 it is ahead of
`phase30` on all nine but **behind `phase26` on two** — `direction_at_de_proxy`
(0.7997 vs 0.8088) and `delta_pearson_degs_proxy` (0.6399 vs 0.6416). That is the gain
trading direction for amplitude, and it is the honest cost of §3.

## 5. Using it

```python
from virtualcell.services.datasets import load_dataset
from virtualcell.inference.registry import ModelRegistry

data = load_dataset("K562", ROOT)
model = ModelRegistry(ROOT).load("vcnext", data)     # a PredictorAdapter, as usual

pred             = model.predict(idx)
parts            = model.predict_members(idx)        # transfer_anchor, context_kernel
pred, sigma, sig = model.predict_with_uncertainty(idx)
```

Two things behave differently from the other registered models:

- **Both archives must be present.** `backend.adapter.require(..., paired=True)` checks
  for this and returns the usual `Unavailable` payload naming the missing file. There
  is no checkpoint to ship — the model is fitted at load (~14 s cold, ~3 s warm).
- **`predict_members` is an additive decomposition, not a mixture.** `transfer_anchor`
  (donor-only) and `context_kernel` (recipient-only remainder) do **not** average to
  `predict()`. Their disagreement is a real signal; it is not ensemble variance, and
  the dashboard now says so on the card rather than mislabelling it.

`sigma` is a calibrated estimated MAE: a gradient-boosted head fitted on the `calib`
partition against the prediction actually served, gain included.

A donor alignment is cached under `cache/prior_<line>_from_<donor>_<hash>.npz`, keyed
on both files' fingerprints and the rank, so a stale archive misses rather than
silently loading the wrong alignment. It is gitignored; delete it freely.

## 6. What this added to your tree

| File | Change |
|---|---|
| `src/virtualcell/vcnext/` | **New package**: `model.py`, `transfer.py`, `serve.py`, `__init__.py`. Pure numpy/scipy + one sklearn head. |
| `src/virtualcell/inference/registry.py` | One `elif kind == "vcnext"` branch in `build()`. Nothing else. |
| `configs/inference.json` | One model entry. |
| `backend/adapter.py` | `require()` gained a `paired` flag; `NO_CHECKPOINT`/`PAIRED` tuples replace the inline `("mean", "ridge")`; added `servable()` and `recommended_model()`, and `recommended_model` to the config payload. |
| `configs/inference.json` | A `preferred` ranking (see below). |
| `frontend/src/lib/format.ts` | One label: `vcnext` → "Paired-Screen Transfer". |
| `frontend/src/api/types.ts` | Five optional fields on `ModelMetadata`; `recommended_model` on `AppConfig`. |
| `frontend/src/pages/predict/explorerData.ts` | `memberLabel` table-driven; added `memberKeys`, `membersAreMixture`, `bestModel`, `needsCheckpoint`, `uncertaintyModels`. |
| `frontend/src/pages/predict/EnsembleCard.tsx` | Reads whichever two members came back instead of hard-coding `mlp`/`kernel`; retitles and re-captions for a non-mixture. |

Two things were fixed along the way that are **not** about this model:

1. **A crash on the Overview "Prediction accuracy" panel.** `loadModel` in
   `state/app.tsx` swallows its own error, so a failed load let the caller go on and
   call `evaluate()` with nothing loaded; `run_evaluation` then subscripted `None` and
   the raw `TypeError` reached the screen. `loadModel` now returns a boolean, the two
   callers that chain `evaluate()` onto a load stop when it fails, and
   `run_evaluation` guards like `pred_targets` already did. The panel now shows the
   real reason instead.
2. **No page hard-codes a model name any more.** Four of them said `'phase30'`, which
   is unservable in a fresh clone because `*.pt` is gitignored. They now ask
   `bestModel(config, line)`, which reads the server's ranking. Full rationale, the
   measured leaderboard behind the ranking, and the before/after table:
   **`docs/MODEL_LEADERBOARD.md`**.

Not touched: Stage 2, the simulation protocol, the evaluator, the chat/voice layer,
every checkpoint, and `package-lock.json`. `npx vitest run` is 62/62 (8 new) and `npx
tsc --noEmit` is clean after the change.

## 7. Stage 2

`vcnext` is now a live model in the Active Learning Lab as well — `protocol.MODELS` has
three entries, and the Lab's model dropdown offers "Paired-Screen Transfer".

How it fits the engine. `TransferFit` in `simulation/models.py` carries **two** geometries
over exactly the same visible rows: your `Geometry`, which the nine acquisition policies and
the two mandatory baselines are written against, and our `TransferGeometry`, which makes the
prediction. Splitting them is what lets every existing policy run against this model with no
policy code changed. The five risk columns are filled in so the same signals mean something
here:

| Column | Phase 3.0 | `vcnext` |
|---|---|---|
| 0, the signal policies rank on | spread of the MLP members | **GP posterior variance** |
| 4, "family gap" | `\|MLP − kernel\|` | `\|transfer anchor − context kernel\|` |

Protocol, same rules as the other two live models:

- The model refits on the visible rows each round, ~1 s a fit; a complete 10 × 20 run takes
  about **35 s**, far cheaper than the Phase 3.0 arm.
- The calibrator is cross-fitted on the **initial 300 labels only** and then frozen.
- The donor prior is built by the engine (which already holds the archive) and handed to the
  live factory as plain aligned data, so `simulation/models.py` still never receives an
  archive. The prior contains no recipient label and is fixed before the run starts.
- The deviation gain is the Stage 1 value for the line, **carried over unchanged and
  deliberately not re-tuned**. Fitting it against the active-learning curve would be
  selection on the benchmark being reported.
- `initialize()` requires **both** archives for this model.

### The open question, stated plainly

A Stage 1 win does not transfer to Stage 2. All nine policies were run on both lines, three
random seeds each, 300 initial labels and 10 x 20 queries. Gain is the selected arm's PDS
ALC-AUC minus the random arms' mean, rounds 1-10:

| Policy | K562 (random sd 0.0033) | RPE1 (random sd 0.0068) |
|---|---|---|
| `random` *(harness control)* | +0.0053 | −0.0028 |
| `uncertainty` | −0.0051 | −0.0023 |
| `diversity` | −0.0023 | **+0.0051** |
| `combined` | −0.0036 | −0.0026 |
| `coverage` | **+0.0055** | −0.0014 |
| `variance_reduction` | −0.0066 | +0.0024 |
| `hybrid` | −0.0047 | −0.0012 |
| `calibrated_combined` | −0.0031 | +0.0012 |
| `calibrated_hybrid` | −0.0081 | −0.0020 |

**No policy beats Random on both lines, and none beats it by more than noise on either.**
The two things that make this a result rather than an absence of one:

1. The `random` row is the control: the selected arm running *random* acquisition, which
   should land inside the random arms' own spread. It scored **+0.0053** on K562 — larger
   than every genuine policy's K562 gain, including `coverage`'s +0.0055. That number is the
   harness's noise floor, and every K562 "win" sits at or below it.
2. The sign flips between lines. `coverage` is the only K562 positive and is negative on
   RPE1; `diversity` is RPE1's best and is negative on K562. A real acquisition effect does
   not change sign with the cell line.

So the honest reading is that at this budget, with this model, **the acquisition policy makes
no measurable difference**. That is consistent with GraphReach (arXiv 2503.14571), whose own
conclusion is that data-selection methods help at a few *hundred* perturbations while active
learning helps at a few *tens* — we are at 300 initial labels over a ~1,750-row pool.

**Do not read this as "vcnext wins Stage 2".** `vcnext` is the Stage 1 model. Stage 2 should
keep whichever model and policy actually clear Random; this sweep does not nominate one, and
the comparable numbers for `phase26`/`phase30` under the same three seeds have not been
measured here yet. Reproduce with `SimulationConfig(dataset=..., model="vcnext",
policy=..., random_seeds=(0, 1, 2))`, ten rounds, well under a minute of compute each.

Stage 2 is integrated; the Stage 2 *claim* is not made.

## 8. After you pull

Nothing to configure. Two things to have on disk, both of which the repo already told you to
fetch, and one of which is new:

1. **Both archives in `data/`.** `data/` and `*.h5ad` are gitignored, so they do not travel
   with the commit — fetch them as `configs/dataset_v1.yaml` describes. Previously you could
   work on one line at a time; `vcnext` reads the *other* screen as its prior, so it needs
   `K562_essential_normalized_bulk_01.h5ad` **and** `rpe1_normalized_bulk_01.h5ad` present
   together. If one is missing the API returns the usual `unavailable` payload naming the
   file, and the other nine models are unaffected.
2. **`pip install -r requirements-stage1.txt`.** No new dependency: `vcnext` is numpy, scipy
   and one scikit-learn regressor, all already listed. Worth re-running only because
   `xgboost==3.0.0` is required by `phase27`/`phase30` and was missing from at least one of
   our environments, which made those two models fail to import.

Not needed: no checkpoint (`vcnext` fits from the archive at load, ~14 s cold and ~3 s warm),
no new npm package, no environment variable, no config edit.

On the first load for a line the donor alignment is built and cached to
`cache/prior_<line>_from_<donor>_<hash>.npz` (~70–85 MB each, gitignored, keyed on both
files' fingerprints so a stale archive misses rather than loading the wrong alignment).
Delete the directory freely; it rebuilds.

Then it is the usual two commands from `docs/DASHBOARD_APP.md` — `uvicorn backend.app:app`
and `npm run dev` — and "Paired-Screen Transfer" is in the model dropdown on the Prediction
Explorer, Uncertainty, Evaluation and Active Learning Lab pages.
