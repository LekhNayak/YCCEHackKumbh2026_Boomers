# Inference & Services — Handoff

**For:** whoever is building the inference layer and the service around it.
**Goal:** one system where models can be swapped and ensembled without the callers changing.
**Status of the modelling side:** Phase 1 → 1.5 → 2 → 2.5 are done. The dashboard is not.

Read §1 before designing anything. Three properties of this system will surprise you, and
all three constrain the API shape. Everything after §1 assumes you know them.

---

## 1. The three constraints that shape everything

### 1.1 A checkpoint is **not** standalone — it needs the original H5AD

Neither model family stores enough to predict on its own.

**Phase 2.5 checkpoints** (`outputs/phase25/**/[policy].pt`) contain:

```python
{"ids", "members", "recipe", "rank", "fingerprint",
 "risk_mean", "risk_scale", "risk_weights", "risk_intercept"}
```

`ids` is a list of *row indices*. The PCA basis, the features and the kernel are all
rebuilt from the archive at load time — see `replay25.restore_prediction`, which constructs
`Geometry(ids, data.delta[ids], data.target_col, data.target_symbol, rank)`. It also
**raises if `state["fingerprint"] != data.fingerprint`**.

**Phase 1/1.5 checkpoints** (`gpc_pds.pt`, `gpc_rlr_v1.pt`) contain `basis`, `mean_profile`,
`state_dict`, `config`, `n_features` — but **not** the feature standardisation (`mu`,
`sigma`). I verified this: `any(k in ck for k in ('mu','sigma')) == False`. So you must
re-run `features.build_features(...)` with the *same* train indices to reproduce them. That
is a real gap, not a design choice — see §9.1.

**Service implication:** the process must load the H5AD at startup and keep it resident
(~80–105 MB dense per cell line). A model artifact alone is not deployable.

### 1.2 Inference is **transductive and index-based**, not feature-based

Every predictor takes **row indices into the loaded panel**, not a feature vector and not a
gene symbol:

```python
out = model.predict(q, recipe, floor)   # q = np.ndarray of row indices
```

`Geometry` is built over the whole panel; a target's features are derived from its *column*
across observed rows. So **you cannot serve a gene that is not already a row in the loaded
dataset.** A genuinely novel gene would need its readout column appended to the matrix first,
which nothing currently supports at request time.

**Service implication:** your public API should be *"score these target genes from the loaded
dataset"*, not *"score this arbitrary gene"*. Resolve symbols/Ensembl IDs → row indices at
the edge and reject unknown ones with a clear 4xx. Do not invent a feature vector.

### 1.3 Everything is a delta; there is no absolute expression anywhere

`.X` in the source files is already a z-normalised **shift against non-targeting controls**
(§5.1). Predictions are deltas. There is no route back to absolute expression from these
files. Don't let a UI imply otherwise, and don't "add back a baseline" — there isn't one.

---

## 2. Data contract

Load with `virtualcell.data.load_perturbation_data(path, cell_line)` → `PerturbationData`:

| Field | Shape / type | Meaning |
|---|---|---|
| `delta` | `(n_targets, n_genes)` float32 | one row per **target gene**, replicates already averaged |
| `target_key` | `(n_targets,)` str | **unique** id — use this for splits and caching |
| `target_ensg` | `(n_targets,)` str | Ensembl id, or the literal `"nan"` when absent |
| `target_symbol` | `(n_targets,)` str | gene symbol |
| `target_col` | `(n_targets,)` int64 | column of the target's own transcript, or **−1** if not on the panel |
| `control_delta` | `(n_controls, n_genes)` float32 | non-targeting replicate rows (109 K562 / 130 RPE1) |
| `gene_ensg`, `gene_symbol` | `(n_genes,)` str | panel identifiers |
| `fingerprint` | str | `size:sha256head+tail` — **check this against the checkpoint** |

| | K562 | RPE1 |
|---|---|---|
| Targets | 2,057 | **2,393** |
| Genes (after cleaning) | 8,563 | 8,747 (ATF3, CCL2 dropped) |
| Targets on the measured panel | 1,868 (90.8%) | 2,107 (88.1%) |

**Identifier rules that will bite you:**

- Join on **Ensembl ID, never symbol**. Zero of 2,285 perturbation labels match a measured
  `gene_name` string — labels carry symbols, `var_names` carry Ensembl IDs.
- RPE1 has three targets whose Ensembl ID is the literal string `"nan"` (`RBM14-RBM4`,
  `NEDD8-MDP1`, `PRSS50`). `target_key` keys those by `SYMBOL:<symbol>`. **Use `target_key`
  as the primary key** or you will silently merge three distinct perturbations.
- Controls are identified by obs name (`non-targeting`), **not** by the `core_control` flag,
  which covers only 97 of 109 in K562.

The `floor` argument every predictor wants is the per-gene control noise:
`control_delta.std(axis=0, ddof=1)`.

---

## 3. What exists today

### 3.1 Phase 2.5 `Predictor` — the current best (`src/virtualcell/challengers.py`)

Two model families under one object, mixed by a named recipe:

- **Deep**: 3 × `Residual` MLPs (width 128) predicting coefficients over a rank-32 eigenbasis,
  reconstructed via `reconstruct(g, coeff, q)`.
- **Kernel**: kernel ridge over a kernel combining response similarity **and a gene-symbol
  spelling heuristic** (see the warning in §6.3).
- **Baselines**: `mean`, `ridge` via `Predictor.candidates(q)`.

```python
RECIPES = {"deep": (1., 0.), "kernel": (0., 1.), "blend": (.5, .5),
           "kernel_heavy": (.25, .75), "shrunk_blend": (.25, .5),
           "shrunk_deep": (.65, 0.), "shrunk_kernel": (0., .65)}
# mix = a*deep + b*kernel + (1-a-b)*mean_profile
```

`predict(q, recipe, floor, single=False) -> Prediction(pred, risk, single)`
where `risk` is `(len(q), 7)` over `RISK_FEATURES`.

### 3.2 Phase 1/1.5 GPC-RLR (`src/virtualcell/model.py`)

```
prediction = mean_profile + alpha * (basis @ coeff(features)) + dip(features) * onehot(target)
```

1,095,201 params; 45 input features (32 readout PCs + 5 column stats + 7 baseline stats +
missing flag); 32-dim output basis; Huber loss; both heads zero-initialised so an untrained
model emits exactly the Perturbation-Mean prediction. `predict_numpy(feats, target_col)` —
and it raises a clear `ValueError` if the feature width doesn't match the checkpoint.

### 3.3 Baselines (`src/virtualcell/baselines.py`)

`ZeroBaseline`, `PerturbationMeanBaseline`, `RidgeLinearBaseline`, `SelfKnockdownBaseline`.
Keep all of them reachable from the service — the mean and ridge baselines are the bar every
claim is measured against, and the dashboard needs them as reference curves.

### 3.4 The signature problem you have to solve

The three families are mutually incompatible today:

```python
baseline.predict(n_targets=..., n_genes=..., feats=..., target_col=...)
gpc.predict_numpy(feats, target_col, device=...)
p25.predict(q, recipe, floor, single=...)
```

Unifying these is the core of your task.

---

## 4. Proposed interface (the swap/ensemble design)

Row indices are the only input all three families can accept, and §1.2 says they are the
honest unit anyway. So standardise on indices and let each adapter hold its own context.

```python
# src/virtualcell/serving.py  (to be written)
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Predicted:
    delta: np.ndarray          # (n_query, n_genes) float32
    uncertainty: np.ndarray    # (n_query,) float32, higher = less trustworthy
    components: dict | None = None   # optional per-family parts, for explanations

class Model:
    """Everything the service can score with implements exactly this."""
    name: str
    cell_line: str
    fingerprint: str           # dataset it was fitted against

    def predict(self, idx: np.ndarray) -> Predicted: ...
```

Then one thin adapter per family — `MeanAdapter`, `RidgeAdapter`, `GPCAdapter`,
`Phase25Adapter` — each constructed with whatever it needs (dataset handle, feature space,
device, recipe). The service only ever sees `Model`.

**Registry.** A small dict keyed by `(cell_line, name)` populated at startup by scanning
`outputs/**` for checkpoints, validating each one's `fingerprint` against the loaded dataset
and **skipping with a logged warning** rather than failing the whole process. Swapping a
model becomes a config change; adding a family becomes one adapter.

**Ensembling is just another `Model`:**

```python
class WeightedEnsemble(Model):
    def __init__(self, members: list[Model], weights: list[float]): ...
    def predict(self, idx):
        preds = np.stack([m.predict(idx).delta for m in members])
        delta = np.tensordot(weights, preds, axes=1)
        return Predicted(delta, uncertainty=preds.std(0, ddof=1).mean(1))
```

This composes: an ensemble of ensembles works, and the measured Phase 1.5 blend (§6.2) is
just `WeightedEnsemble([gpc_pds, gpc_loss], [w, 1-w])`.

**Hard invariants to assert in the adapters** (each has already caused a bug here):

1. `fingerprint` matches the loaded dataset — else refuse to load.
2. Feature width matches the checkpoint — `model.py` already raises on this.
3. `idx` are in range, unique, and `int64`.
4. Output is finite; `delta.shape == (len(idx), n_genes)`.
5. All ensemble members share a cell line and fingerprint — never mix K562 and RPE1.

---

## 5. Findings — the dataset

### 5.1 What the files actually are

Pseudobulk, **one row per CRISPRi perturbation, not per cell**. `obs` is indexed by
`gene_transcript`, formatted `{id}_{SYMBOL}_{P1|P2|P1P2}_{ENSG}`. `.X` is already a
z-normalised relative expression shift against non-targeting controls — centred near zero,
negative values throughout, **0.00% exactly-zero entries**, and control rows near zero by
construction. There is no `layers`, no `raw`, no `uns`.

Do not recompute the delta. `configs/dataset_v1.yaml` sets `recompute_delta: false`.

### 5.2 Over half of all perturbations do nothing measurable

**52.9% of K562 targets** (35.5% RPE1) have an L2 norm at or below the 95th percentile of
the *control* rows. This is the single most important fact about the problem:

- Predicting the perturbation mean everywhere gives a **better MAE** than most real models
  and **exactly 0.500 PDS**. That is the collapse trap the track is built around.
- MAE is a guardrail, never the objective. **Select on PDS.**
- Any UI that ranks targets by predicted effect will put the interesting ones at the top and
  a long tail of indistinguishable nulls below. Say so in the UI.

### 5.3 The self-knockdown dip is real but cannot score

The target's own transcript drops in **90.9% of K562 targets** (median −0.712, vs +0.005 for
a random gene). But PDS **excludes the target gene**, so a dip-only predictor scores >0.9
without exclusion and *at chance* with it (`tests/test_metrics.py` asserts both).

Show the dip in the UI — it is what a biologist checks first — but never let it into a score.

### 5.4 Data defects, already handled

- RPE1: 253 infinities confined to `ATF3` and `CCL2`; both columns dropped, not imputed.
- `core_control` ≠ "is a control" (97 of 109).
- Replicates (P1/P2/P1P2) are collapsed before any split; they would otherwise leak.

### 5.5 Response structure

Moderately low-rank: 128 PCs explain 60% of variance in K562, 32 PCs ~47%. Ablation picked
**k=32 over k=128** — same PDS margin, better fidelity, fewer parameters. The matrix has
**zero sparsity**, so sparse storage is strictly worse; keep it dense.

---

## 6. Findings — model behaviour

### 6.1 Where it stands (K562, Phase 2.5 corrected protocol, 500 observed rows)

| | selected model | Ridge | Mean |
|---|---|---|---|
| PDS | **0.6159** | 0.5734 | 0.5000 |
| MAE | **0.1116** | 0.1225 | 0.1133 |
| dispersion | 1.346 | — | 0.000 |

Not collapsed (dispersion 1.35 vs 0.0 for the mean), and well clear of both baselines on PDS.

Model selection is automatic: 3-fold CV **inside the initial 300** picks the best recipe
subject to an MAE gate. For this start it chose `deep@12` (PDS 0.595 vs kernel 0.570, blend
0.577). **Expect the chosen recipe to differ per cell line and per start** — your service must
read it from the checkpoint (`state["recipe"]`), never hard-code it.

### 6.2 The blend trade-off (Phase 1.5)

PDS-selected and loss-selected checkpoints sit on a real Pareto front: w=1.00 maximises PDS,
w=0.50 recovers most of the fidelity (DES* 0.748 vs 0.726, δ-Pearson 0.432 vs 0.382) at
nearly the same PDS. Validation picks w=1.00 on both cell lines. **Expose the weight as a
runtime knob** — different users want different points on that curve.

### 6.3 Two cautions you must surface in the product

**The kernel uses a gene-symbol spelling heuristic.** `Geometry.kernel` adds weight when
symbol prefixes match. `docs/PHASE_2_5.md` warns plainly: *"Prefix overlap can flatter
generalization."* A gene whose symbol shares a prefix with a training gene (gene families,
numbered paralogs) may be scored optimistically for reasons that are not biological. There
are name-overlap slices in `grouped.json`. **Do not ship a confidence number without
checking that slice**, and consider exposing `symbol_match` from the risk vector.

**Targets off the panel behave differently.** 30 of 309 "missing" targets scored *better*
(MAE 0.084, PDS 0.722) than the 279 measured ones (MAE 0.115, PDS 0.605) — they are mostly
null, so the mean profile fits them well. Don't present that as the model understanding them.

### 6.4 Uncertainty is the weakest part — treat it as advisory

Spearman ρ against held-out MAE on the calibration panel (K562):

| Estimator | ρ(MAE) | ρ(effect size) | ρ by effect tercile |
|---|---|---|---|
| `deep_sd` (ensemble disagreement) | +0.112 | +0.150 | +0.244 / −0.115 / −0.251 |
| `distance` | **−0.227** | −0.265 | −0.195 / +0.060 / +0.235 |
| `noise_adjusted` | +0.071 | +0.093 | +0.330 / −0.007 / −0.349 |
| **`estimated_mae`** (the fitted head) | **+0.274** | +0.281 | +0.223 / −0.026 / +0.158 |

The fitted risk head is the best available (+0.27) and is what the checkpoint stores. But:

- Much of it is **effect-size re-discovery** (ρ(effect) ≈ +0.28), not error prediction.
- It **inverts across terciles** — within the middle band it is ~0 or negative.
- `distance` is *negatively* correlated with error, i.e. the intuitive "far from training
  data = less reliable" reading is backwards here.
- The diagnosed cause: ensemble disagreement runs **4–8× below the assay's own noise floor**
  (K562 member SD 0.0128 vs control noise 0.1044), so there is little signal to rank on.

**Product guidance:** present uncertainty as a coarse 3-band hint at most, label it as
estimated absolute error (it includes measurement noise, not just epistemic), and never gate
an automated decision on it.

### 6.5 Active learning: the corrected protocol overturns the earlier result

Phase 2 reported that the `combined` policy beat Uniform Random and replicated across two
K562 split seeds. **Phase 2.5 fixed a leak in that experiment** — the acquisition pool
included validation targets that were also driving checkpoint selection, and scoring used the
calibration panel. Under the corrected protocol:

Δ PDS-AUC against Uniform Random, both starting subsets, with the random-seed spread (sd)
that a margin has to clear to mean anything:

| Policy | K562 s=20261218 (sd .0046) | K562 s=9137 (sd .0026) | K562 mean | RPE1 s=20261218 (sd .0042) | RPE1 s=9137 (sd .0012) | RPE1 mean |
|---|---|---|---|---|---|---|
| uncertainty | +0.0037 | −0.0003 | +0.0017 | +0.0033 | +0.0009 | +0.0021 |
| diversity | −0.0029 | +0.0017 | −0.0006 | **+0.0062** ✓ | **+0.0043** ✓ | **+0.0052** |
| combined | −0.0016 | −0.0009 | −0.0013 | +0.0013 | −0.0026 | −0.0007 |
| calibrated | +0.0036 | −0.0041 | — | +0.0029 | −0.0018 | — |
| calibrated_combined | +0.0017 | −0.0051 | — | +0.0021 | −0.0034 | — |

Two conclusions, and they reverse what Phase 2 reported:

- **On K562, nothing works.** No policy clears the random spread at either start, and
  `combined` — the Phase 2 "winner" — is *negative* at both (−0.0016, −0.0009).
- **On RPE1, `diversity` replicates.** It clears the spread at both starts (+0.0062, +0.0043)
  and is the only policy that does. Phase 2 had diversity *losing* on K562, so the surviving
  finding is the one I originally predicted from the data and then talked myself out of.

**Build the dashboard to show this honestly**, not to assert a win: draw the random band,
plot every policy inside it where that is the truth, and label which cell line and start each
curve comes from. `outputs/phase2/` is history — its curves were produced under the leaky
pool and cannot establish anything.

---

## 7. Service API sketch

```
GET  /cell-lines                       -> loaded lines, fingerprints, target counts
GET  /models?cell_line=K562            -> registry entries, each with name/recipe/fingerprint
POST /predict                          -> {cell_line, model, targets:[symbol|ensg], ...}
                                          resolves to indices; 422 on unknown targets
POST /ensemble/predict                 -> {members:[{model, weight}], targets:[...]}
GET  /runs/{run_id}/curves             -> learning curves + the random band, for plots
GET  /runs/{run_id}/batches            -> per-round selected symbols + risk components
```

The acquisition logs already hold what batch-explanation screens need: per round the selected
indices, the selected symbols, mean uncertainty of the batch vs the pool mean, and the
evaluation scores. Serve those from disk; do not recompute.

**Non-negotiables:** never load a checkpoint whose fingerprint disagrees with the dataset;
never mix cell lines in one ensemble; return the model name, recipe and fingerprint in every
prediction response so a result can always be traced to the artifact that produced it.

---

## 8. Performance envelope (measured, CPU, no GPU)

| Operation | Cost |
|---|---|
| Load + clean one H5AD | ~5 s, peak ~400 MB |
| Build the feature space | 4.4 s (K562) |
| Train GPC-RLR | 15 s (K562) / 46 s (RPE1) |
| Inference, 618 targets | < 1 s (~1 ms/target) |
| Checkpoint size | 7.2 MB (GPC) |

Inference is cheap; **loading is the expensive part**, so load once at startup and keep both
cell lines resident (~1 GB total is comfortable). No GPU needed for serving.

`Predictor.predict` already chunks member-disagreement in blocks of 64 rows to bound CPU
memory — keep request batches bounded for the same reason.

---

## 9. Known gaps — please fix these as you go

1. **GPC checkpoints lack `mu`/`sigma`.** Add them in `train.train_model`'s `torch.save`.
   Until then, GPC inference silently depends on recomputing features from the same train
   indices. This is the one change that would make those checkpoints standalone.
2. **No `serving.py`.** §4 is a proposal, not code.
3. **No symbol/ID → row index resolver.** Needs to handle the `"nan"` Ensembl cases and
   return a clear error for unknown targets.
4. **Both starting subsets have completed** for both cell lines in run
   `20261218T083202Z` — read the per-line `summary.json` for the cross-start average rather
   than a single start, and treat the two-start spread as descriptive, not significant.
5. **`final` partition has never been read.** It is good for exactly one scoring pass — do not
   let a service touch it.
6. **Notebooks have never run on Kaggle.** Validated locally only.

---

## 10. Before you call it done

```bash
python tests/test_metrics.py     # 9 checks: PDS conventions, BH-FDR, split hygiene
python tests/test_phase2.py      # 15 checks: oracle guarantees, policies, ALC-AUC
```

Add to those:

- A round-trip test: `restore_prediction` on a saved checkpoint reproduces the predictions
  stored alongside it. The Phase 2.5 worker already does this at the start of every replay —
  mirror it in the service's startup health check.
- A fingerprint-mismatch test: loading a K562 checkpoint against RPE1 data must raise.
- A registry test: a corrupt or stale checkpoint is skipped with a warning, not fatal.

Useful reading, in order: `docs/PHASE_2_5.md` (current protocol),
`docs/DATASET_AUDIT_REPORT.md` (the data), `docs/CELL_EVAL2_COMPATIBILITY.md` (**why our DES
and δ-Pearson are local surrogates and must be labelled as such in any UI**),
`docs/PHASE_2_COMPLETION_REPORT.md` (superseded on active learning — read §6.5 above first).

Ask me about anything in §1 before you build around it; those three constraints are the ones
that will cost you a rewrite if you assume otherwise.
