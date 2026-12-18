# Which model to run, per rubric block

Written for: whoever drives the live stage.

The handbook scores five blocks and the two biggest want **different models**. Running one
model for everything costs points and risks a disqualifier. The dashboard already lets you
choose per stage, so this is a configuration decision, not a code change.

| Rubric block | Points | Run this | Why |
|---|---|---|---|
| Active-Learning Gain (Stage 2) | **30** | `phase30` + policy `hybrid` | the only combination measured to beat Uniform Random repeatedly |
| Perturbation Prediction Fidelity (Stage 1) | **25** | `vcnext` | best PDS, DES and MAE on both lines |
| Uncertainty Calibration | **20** | `vcnext` | Spearman rho 0.39 / 0.40 vs 0.21 / 0.30 |
| Scientific and Engineering Rigor | 15 | — | leakage, seeds, ablations |
| Biologist Triage UX | 10 | — | the dashboard |

## Stage 1 and uncertainty: `vcnext`

The rubric asks for "improvement over Mean and Ridge-Linear baselines on cell-eval2 PDS,
DES, and MAE". On the development partition, through this repository's own evaluator:

| | PDS (cos) | PDS (L1) | DES overlap | MAE | vs Perturbation-Mean | vs Ridge-Linear |
|---|---|---|---|---|---|---|
| K562 `vcnext` | **0.8021** | **0.7049** | **0.2057** | 0.1099 | 0.500 / 0.1126 | 0.567 / 0.1130 |
| K562 `phase30` | 0.6675 | 0.6123 | 0.1440 | 0.1125 | | |
| RPE1 `vcnext` | **0.6923** | **0.6804** | **0.1809** | **0.1536** | 0.500 / 0.1612 | 0.527 / 0.1606 |
| RPE1 `phase30` | 0.6158 | 0.6176 | 0.1330 | 0.1597 | | |

All three rubric metrics, both lines, clear of both baselines. The PDS disqualifier —
"any model that collapses to the dataset average and does not strictly beat the
Perturbation-Mean baseline on PDS fails Stage 1" — is cleared by +0.30 and +0.19 cosine.

Uncertainty is the same model's calibrated sigma, and it is not close:

| | `vcnext` rho | `phase30` rho (mean over 10 recorded runs) | `phase26` rho |
|---|---|---|---|
| K562 | **0.391** | 0.209 (max 0.379) | 0.238 |
| RPE1 | **0.404** | 0.295 (max 0.361) | 0.252 |

That block is worth 20 points on "quantitative correlation between predicted uncertainty
and actual out-of-distribution error", so it is worth as much as most of Stage 1.

## Stage 2: `phase30` + `hybrid`, NOT `vcnext`, and NOT `calibrated_hybrid`

Stage 2 is the largest block at 30 points and carries a hard disqualifier: "active-learning
acquisition that does not beat Uniform Random Acquisition on ALC-AUC fails Stage 2."

Restricting to runs with the five random seeds the handbook mandates:

| line | model | policy | runs | mean gain | positive |
|---|---|---|---|---|---|
| K562 | `phase30` | `hybrid` | 6 split seeds | **+0.00312** | 5/6 |
| K562 | `phase26` | `hybrid` | 6 | +0.00144 | 5/6 |
| K562 | `phase30` | `calibrated_hybrid` | 1 | **−0.01162** | 0/1 |
| RPE1 | `phase30` | `hybrid` | 6 | **+0.00367** | **6/6** |
| RPE1 | `phase26` | `hybrid` | 6 | +0.00352 | 6/6 |
| RPE1 | `phase30` | `calibrated_hybrid` | 1 | **−0.00851** | 0/1 |

`vcnext` is **not** the Stage 2 answer. All nine policies were run against it on both lines
with three random seeds and none clears Random by more than the harness noise floor; the
sign even flips between lines. Details and why that counts as a result are in
`docs/VCNEXT_PAIRED_SCREEN.md` §7. Being best at Stage 1 does not transfer.

### Two defaults were set to lose

`configs/simulation.json` shipped with `"policy": "calibrated_hybrid"` and
`"random_seeds": [0]`. Both are now changed, because both are measurably wrong:

1. **`calibrated_hybrid` loses to Random on both lines** in the only five-seed runs it has
   (−0.01162 on K562, −0.00851 on RPE1), while `hybrid` wins on 11 of 12. Opening the Lab
   on the default policy and pressing run would have walked into the Stage 2 disqualifier
   on stage.
2. **One random seed is not the mandatory baseline.** The handbook specifies "Uniform
   Random Acquisition (20 genes/round averaged across 5 seeds)". With a single seed the
   comparison is a coin flip against one draw: on K562 a single random arm's ALC-AUC spans
   0.5996 to 0.6090, which is three times the gain being measured.

## Running the live stage

- Stage 1 panels (Prediction Explorer, Uncertainty, Evaluation) default to `vcnext` already,
  via `recommended_model` in `/api/config`.
- The Lab now defaults to `phase30` + `hybrid` + five random seeds.
- The oracle swap and the K562 to RPE1 switch work for both models; `vcnext` additionally
  requires both archives present, since it reads the other screen as its prior.
