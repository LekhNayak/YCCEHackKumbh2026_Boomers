# Stage 1 leaderboard — which model is best, and how the app knows

Written for: you, and anyone asking the dashboard why it loaded what it loaded.

## 1. The numbers

Same development partition, same evaluator, same split seed (`20261218`). The `vcnext` row carries the shipped constant gain **and** the per-gene
reallocation. Rows `mean`…`phase30` are your recorded run, `outputs/phase30/run_20261218T103835Z/<line>/scores.json`;
`vcnext` was scored live through `POST /api/prediction/evaluate` in this checkout. The
baselines agree to ten digits across the two sources, which is what makes the rows
comparable.

**K562** (n = 309 development targets)

| model | PDS (cos) ↑ | PDS (L1) ↑ | MAE ↓ | DES overlap ↑ | Direction ↑ | Δ Pearson ↑ | Dispersion → 3.69 | Calls → 541 |
|---|---|---|---|---|---|---|---|---|
| Perturbation-Mean | 0.500 | 0.500 | 0.1126 | 0.000 | 0.760 | 0.448 | 0.00 | 0 |
| Ridge-Linear | 0.567 | 0.538 | 0.1130 | 0.021 | 0.748 | 0.448 | 1.04 | 26 |
| phase25 | 0.626 | 0.536 | 0.1095 | 0.095 | 0.734 | 0.413 | 1.25 | 15 |
| phase26 | 0.620 | 0.563 | **0.1074** | 0.103 | 0.799 | 0.538 | 1.10 | 31 |
| phase27 | 0.609 | 0.582 | 0.1086 | 0.112 | 0.799 | 0.539 | 1.10 | 64 |
| phase30 | 0.667 | 0.612 | 0.1125 | 0.144 | 0.759 | 0.486 | 2.05 | 195 |
| **vcnext** | **0.802** | **0.705** | 0.1099 | **0.206** | **0.815** | **0.621** | **2.47** | **240** |

**RPE1** (n = 359)

| model | PDS (cos) ↑ | PDS (L1) ↑ | MAE ↓ | DES overlap ↑ | Direction ↑ | Δ Pearson ↑ | Dispersion → 1.84 | Calls → 1241 |
|---|---|---|---|---|---|---|---|---|
| Perturbation-Mean | 0.500 | 0.500 | 0.1612 | 0.003 | 0.796 | 0.607 | 0.00 | 1 |
| Ridge-Linear | 0.527 | 0.538 | 0.1606 | 0.037 | 0.780 | 0.592 | 0.54 | 98 |
| phase25 | 0.584 | 0.596 | 0.1572 | 0.117 | 0.796 | 0.635 | 0.69 | 251 |
| phase26 | 0.582 | 0.594 | 0.1567 | 0.117 | **0.809** | 0.642 | 0.66 | 249 |
| phase27 | 0.577 | 0.585 | 0.1552 | 0.098 | 0.802 | **0.642** | 0.61 | 180 |
| phase30 | 0.616 | 0.618 | 0.1597 | 0.133 | 0.779 | 0.601 | 1.01 | 405 |
| **vcnext** | **0.692** | **0.680** | **0.1536** | **0.181** | 0.798 | 0.640 | **1.20** | **504** |

## 2. The verdict

**`vcnext` is the best Stage 1 model on both cell lines.** It wins PDS — the metric the
rules actually gate on — by a wide margin: +0.135 cosine / +0.092 L1 over the next best on
K562, +0.076 / +0.062 on RPE1. It also wins DES overlap outright and is the only model that
gets within reach of the true dispersion and the true DEG call count, which is where the
other three of the six scored cell-eval2 members are capped.

It is **not** a clean sweep, and the losses are worth knowing:

- **K562 MAE**: `phase26` holds it at 0.1074 vs 0.1099. Second place, by 0.0025.
- **RPE1 DE-direction**: `phase26` holds it at 0.809 vs 0.798.
- **RPE1 Δ Pearson on DEGs**: `phase27` holds it at 0.6417 vs 0.6399 — a 0.0018 gap.

All three are the deviation gain trading a little direction and amplitude accuracy for a lot
of discrimination and dispersion; see `docs/VCNEXT_PAIRED_SCREEN.md` §3. Both mandatory
gates clear on both lines regardless: PDS strictly above Perturbation-Mean, MAE below both
Perturbation-Mean and Ridge-Linear.

`phase30` is the best of the checkpoint-backed models and stays the right second choice — it
is ahead of `phase26`/`phase27` on PDS on both lines.

### Stage 2 is a separate question

This leaderboard is Stage 1 only. On Stage 2, `vcnext` runs in the Active Learning Lab but
**no acquisition policy beats Uniform Random by more than the harness noise floor**, on
either line — the full nine-policy table and why it counts as a result is in
`docs/VCNEXT_PAIRED_SCREEN.md` §7. Being best at Stage 1 does not make it the Stage 2 arm.

## 3. How the app uses this

The order is declared once, in `configs/inference.json`:

```json
"preferred": ["vcnext", "phase30", "phase27", "phase26", "ensemble", "ridge", "mean"]
```

`backend.adapter.recommended_model(line, names)` walks that list and returns the **first
entry whose files are actually present** — the archive for every model, the Phase 3.0
checkpoint for the checkpoint-backed kinds, and *both* archives for `vcnext`, which reads
the other screen. Anything registered but unranked is tried after the list, so a new model
is never silently unreachable. It is published per line in `/api/config` as
`recommended_model`.

The dashboard reads that and nothing else. `bestModel(config, line)` in
`frontend/src/pages/predict/explorerData.ts` is the only place a Stage 1 model is chosen,
and the four pages that used to say `'phase30'` now call it:

| Page | Was | Now |
|---|---|---|
| Overview → Prediction accuracy | hard-coded `phase30`, chip read "frozen Phase 3.0" | ranked model, chip reads its label |
| Prediction Explorer | auto-loaded `DEFAULT_MODEL` | auto-loads the ranked model, once config has arrived |
| Uncertainty → Stage 1 | auto-loaded `phase30` | ranked model |
| Evaluation → Stage 1 | dropdown defaulted to `phase30` | dropdown defaults to the ranked model |

Consequences worth stating plainly:

- **Dropping `checkpoints/phase30/<line>/model.pt` into the repo changes nothing.** `vcnext`
  still ranks first. Remove `vcnext` from `preferred` and `phase30` is served again.
- **In a checkout without that checkpoint** — which is what a fresh clone is, since `*.pt` is
  gitignored — the Overview panel used to fail outright. It now serves `vcnext`, which needs
  only the two archives.
- The "missing checkpoint" warning in the Explorer is now asked of the model's *kind*, so it
  no longer fires for `mean`, `ridge` or `vcnext`, none of which has a checkpoint.

To change what the app serves, edit the JSON. There is no model name left in the TypeScript
except `DEFAULT_MODEL`, used only in the moment before `/api/config` arrives.

## 4. Reproducing the table

```bash
python -m uvicorn backend.app:app --port 8000
curl -s -X POST localhost:8000/api/prediction/load -H 'content-type: application/json' \
     -H 'X-Session: leaderboard01' -d '{"line":"K562","name":"vcnext"}'
curl -s -X POST localhost:8000/api/prediction/evaluate -H 'X-Session: leaderboard01'
```

The `scores.full` block is the `vcnext` row; `scores.mean` and `scores.ridge` are recomputed
in the same call and should match the baseline rows above, which is the cross-check that the
two sources are on the same partition.

---

## The prior GNN — scored, and deliberately not in the tables above

`outputs/vcnext/scripts/29_gnn.py` adds a model built only on the handbook's approved frozen
priors: GO annotations and the STRING interaction graph, with **no expression input of any
kind**. It is kept out of the tables above because it is not a shipped model and does not
compete for the dashboard's `recommended_model` — see
[the prior GNN](VCNEXT_PRIOR_GNN.md) for the full argument. Same split seed (`20261218`),
same evaluator, same development partition, so the baseline rows are the ones already in the
tables above and agree to the digit.

| | PDS (cos) ↑ | PDS (L1) ↑ | MAE ↓ | Direction ↑ | Δ Pearson ↑ | Dispersion |
|---|---|---|---|---|---|---|
| **K562** | | | | | | |
| Perturbation-Mean | 0.500 | 0.500 | 0.1126 | 0.760 | 0.448 | 0.00 |
| Ridge-Linear | 0.567 | 0.538 | 0.1130 | 0.748 | 0.448 | 1.04 |
| gnn (GO + STRING) | **0.758** | **0.577** | **0.108** | 0.759 | 0.501 | 2.38 |
| mlp (GO alone, zero hops) | 0.706 | 0.579 | 0.109 | 0.771 | 0.506 | 2.23 |
| gnn_nogo (graph alone) | 0.582 | 0.552 | 0.109 | 0.793 | 0.517 | 1.05 |
| vcnext (shipped) | 0.802 | 0.705 | 0.110 | 0.815 | 0.621 | 2.47 |
| **RPE1** | | | | | | |
| Perturbation-Mean | 0.500 | 0.500 | 0.1612 | 0.796 | 0.607 | 0.00 |
| Ridge-Linear | 0.527 | 0.538 | 0.1606 | 0.780 | 0.592 | 0.54 |
| gnn (GO + STRING) | **0.645** | **0.596** | **0.155** | 0.777 | 0.570 | 0.97 |
| mlp (GO alone, zero hops) | 0.636 | 0.599 | 0.160 | 0.767 | 0.568 | 1.22 |
| gnn_nogo (graph alone) | 0.531 | 0.533 | 0.157 | 0.802 | 0.617 | 0.45 |
| vcnext (shipped) | 0.692 | 0.680 | 0.154 | 0.798 | 0.638 | 1.20 |

Two things to read off this table:

1. **The GNN clears both mandatory baselines on both lines** on PDS-cosine, PDS-L1 and MAE,
   using no measured expression at all. The donor-free control elsewhere in this project
   reached 0.577 PDS-L1 *with* expression; this reaches 0.577 / 0.596 without it.
2. **The graph itself is nearly redundant.** `gnn − mlp` is −0.0013 (K562) and −0.0029
   (RPE1) on PDS-L1 — the zero-hop control matches it. Message passing helps only
   PDS-cosine (+0.051 / +0.009), and the two arms' errors correlate 0.967 / 0.921. The
   result is carried by GO annotations, not by the graph, and is presented that way.

`DES overlap` and `Calls` are absent because this model has no fitted significance z-scale;
those two columns are only meaningful for a model that has been through
`fit_z_scale`, and the GNN has not, since it is not shipped.
