# Model integration guide — Phase 3.0

Written for: whoever builds the Stage 2 inference engine and the dashboard.

Read `docs/INFERENCE_HANDOFF.md` §1 first. Its three constraints all still hold for
Phase 3.0 and none of them is negotiable:

1. **A checkpoint is not standalone.** The kernel is transductive; it rebuilds its
   observed labels from the matching H5AD at load time. The archive must be
   resident.
2. **Inference is index-based**, not feature-based. You score row indices into a
   loaded panel, never an arbitrary gene.
3. **Everything is a delta** against non-targeting controls. There is no route back
   to absolute expression.

What Phase 3.0 adds: the PCA basis, the frozen feature matrix, the feature ordering,
every family's parameters, the stacking weights, the correction and the uncertainty
calibrator are all inside the checkpoint. The only thing taken from the archive at
load time is the observed label matrix for the recorded training rows.

---

## 1. The interface

```python
from virtualcell.data import load_perturbation_data
from virtualcell.phase30.model import Phase30Model

d = load_perturbation_data("data/K562_essential_normalized_bulk_01.h5ad",
                           "K562", fixed_panel=True)      # fixed_panel is required
model = Phase30Model.load("checkpoints/phase30/K562/model.pt", d)

idx = np.array([17, 42, 1003], dtype=np.int64)   # row indices, unique, unseen in training

pred              = model.predict(idx)                      # (n, n_genes) float32
members           = model.predict_members(idx)              # {"mlp": ..., "kernel": ...}
pred, sigma, sig  = model.predict_with_uncertainty(idx)      # sigma: (n,) float32
model.save("somewhere/model.pt")                             # returns the byte size
```

`Phase30Model.fit(data, train_idx, seed=None)` is the training entry point and is
what `scripts/run_phase30.py` calls; a service never needs it.

Contract, all enforced in `Phase30Model` and covered by `tests/test_phase30.py`:

| Guarantee | Behaviour |
|---|---|
| Fingerprint mismatch | `load` raises `ValueError`. Never serve a checkpoint against the wrong archive. |
| Query contains a training row | `predict` raises `ValueError`. The kernel cannot score a row it was fitted on. |
| Duplicate or non-1-D query | raises `ValueError`. |
| Self-knockdown constant drift | `load` raises if the rebuilt `dip` differs from the stored one. |
| Output | finite, `(len(idx), n_genes)`, float32, with the target's own transcript set to the training-median dip. |
| Reload fidelity | `scripts/verify_phase30.py` reproduces the archived development predictions; measured difference is exactly 0.0. |

## 2. Adapting to the proposed `Model` protocol

`INFERENCE_HANDOFF.md` §4 proposes a common `Model` protocol. Phase 3.0 satisfies it
with a four-line adapter — no wrapper logic, because the signatures already line up:

```python
class Phase30Adapter:                       # name, cell_line, fingerprint, predict
    def __init__(self, path, data, name):
        self.m, self.name = Phase30Model.load(path, data), name
        self.cell_line, self.fingerprint = data.cell_line, data.fingerprint

    def predict(self, idx):
        delta, sigma, _ = self.m.predict_with_uncertainty(idx)
        return Predicted(delta, sigma, components=self.m.predict_members(idx))
```

For the registry: key on `(cell_line, "phase30")`, validate `fingerprint` before
insertion, and skip a stale checkpoint with a logged warning rather than failing the
process — the loader raises a clear `ValueError` you can catch.

## 3. What the checkpoint contains

| Key | Contents |
|---|---|
| `schema`, `phase` | `3`, `"3.0"` — refuse anything else |
| `fingerprint` | `size:sha256head+tail` of the archive it was fitted against |
| `ids` | training row indices; the kernel rebuilds `g.y = data.delta[ids]` from these |
| `basis`, `features` | the exact fitted PCA basis and the frozen feature matrix |
| `feature_order` | `["pc1", …, "pcN", "col_mean", "col_sd", "col_absmax", "measured_flag"]` |
| `weights`, `correction` | stacking weights and the validation-selected correction |
| `calibrator` | `{keys, mu, sd, w}` — the non-negative uncertainty map |
| `fits` | per-family state: neural `state_dict`s and scales, kernel parameters, XGBoost booster bytes, or an exact affine map for the linear families |
| `cfg`, `metadata`, `dip` | configuration, run provenance, the self-knockdown constant |

It is written with `torch.save` and read with `weights_only=False`, because it
carries plain Python configuration alongside tensors. **Load only checkpoints this
repository produced**; do not accept an uploaded one in a service.

## 4. Uncertainty: what to show and what not to

`predict_with_uncertainty` returns a calibrated estimate of **mean absolute error
per target**, plus the raw signals it was built from:

| Signal | Meaning |
|---|---|
| `bootstrap_sd` | kernel refitted on 80% row subsamples, spread across refits |
| `mlp_sd` | deep-ensemble member spread |
| `mc_dropout_sd` | MC dropout spread, seeded so it is reproducible |
| `family_gap` | disagreement between the ensemble members |
| `distance` | 1 − best available similarity to a training row |
| `magnitude` | mean absolute predicted deviation from the observed mean |

Rules for the product, unchanged from Phase 2.5 and still true at ρ ≈ 0.36:

- Present at most a coarse three-band hint. Spearman against held-out error is
  0.357 (K562) and 0.280 (RPE1) — informative, not decisive.
- Label it as estimated absolute error. It includes measurement noise, not just
  epistemic uncertainty.
- Never gate an automated decision on it.
- **Do not surface `distance` as "reliability".** It is negatively correlated with
  error on both lines; the intuitive reading is backwards.
- Roughly four fifths of the signal is effect-size re-discovery. A large predicted
  effect and an unreliable prediction are not the same thing, and this number
  cannot cleanly separate them.

## 5. Things that will bite you

- `fixed_panel=True` is required. Without it the panel is derived from the data and
  the feature width can differ from the checkpoint's.
- Join on `target_key`, never on symbol, and never on Ensembl ID alone — RPE1 has
  three targets whose ID is the literal string `"nan"`.
- Never mix cell lines in one ensemble. The panels differ (8,563 vs 8,747 genes).
- The `final` partition must stay unscored. It is good for exactly one pass.
- The two cell lines have different tuned kernels and different corrections. Read
  both from the checkpoint; hard-coding either is a bug.
- Both checkpoints live under `checkpoints/phase30/`, and `*.pt` is git-ignored, so
  a fresh clone has no weights. Re-create them with
  `python -B scripts/phase30_jobs.py start --sequential` (under six minutes per
  line) and copy from `outputs/phase30/<run>/<line>/model.pt`.

## 6. Startup health check

Run this before serving. It is the same check the worker performs after freezing:

```powershell
.\.venv\Scripts\python.exe -B scripts/verify_phase30.py
```

It loads every frozen checkpoint, reproduces the archived development predictions,
exercises `predict_members` and `predict_with_uncertainty`, and writes
`checkpoints/phase30/verification.json`. A non-zero `max_abs_difference` means the
archive, the code or the checkpoint has moved and the model must not be served.
