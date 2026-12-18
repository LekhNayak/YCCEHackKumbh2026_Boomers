"""Generate the five Phase 1 Kaggle notebooks, then validate them with nbformat.

    python scripts/make_notebooks.py

Kept as a generator rather than five hand-maintained .ipynb files so the shared
bootstrap/header blocks cannot drift apart between notebooks.
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
NB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "notebooks")
SEED = 20261218

BOOTSTRAP = '''\
# --- bootstrap: locate the virtualcell package and the Replogle H5AD files -------------
import os, sys, glob

def _find_package():
    """Return a sys.path entry containing virtualcell/, or None."""
    cands = [os.path.abspath(os.path.join(os.getcwd(), "..", "src")),
             os.path.abspath(os.path.join(os.getcwd(), "src")),
             "/kaggle/working/src", "/kaggle/working/repo/src"]
    cands += sorted(glob.glob("/kaggle/input/*/src")) + sorted(glob.glob("/kaggle/input/*"))
    for c in cands:
        if os.path.isdir(os.path.join(c, "virtualcell")):
            return c
    return None

_pkg = _find_package()
if _pkg is None:
    raise FileNotFoundError(
        "Could not find the 'virtualcell' package.\\n"
        "On Kaggle: upload the repo's src/ folder as a Kaggle Dataset and attach it via\\n"
        "  Add Input > Datasets,  or  !git clone <repo-url> /kaggle/working/repo\\n"
        "See docs/KAGGLE_SETUP.md section 2.")
if _pkg not in sys.path:
    sys.path.insert(0, _pkg)
print("virtualcell package found at:", _pkg)

DATA_FILES = {"K562": "K562_essential_normalized_bulk_01.h5ad",
              "RPE1": "rpe1_normalized_bulk_01.h5ad"}
EXPECTED_BYTES = {"K562": 79766954, "RPE1": 95350546}

def find_data_dir(required=("K562", "RPE1")):
    cands = [os.path.abspath(os.path.join(os.getcwd(), "..", "data")),
             os.path.abspath(os.path.join(os.getcwd(), "data")),
             "/kaggle/working/data"]
    if os.path.isdir("/kaggle/input"):
        for d in sorted(os.listdir("/kaggle/input")):
            cands += [f"/kaggle/input/{d}", f"/kaggle/input/{d}/data"]
    for c in cands:
        if all(os.path.exists(os.path.join(c, DATA_FILES[k])) for k in required):
            return c
    raise FileNotFoundError(
        "Replogle H5AD files not found. Looked in:\\n  " + "\\n  ".join(cands)
        + "\\nRun notebook 00 with Internet enabled, or attach a Kaggle Dataset holding\\n"
          "both .h5ad files. See docs/KAGGLE_SETUP.md section 1.")

ON_KAGGLE = os.path.isdir("/kaggle/working")
OUT_ROOT = "/kaggle/working/outputs" if ON_KAGGLE else os.path.abspath(
    os.path.join(os.getcwd(), "..", "outputs"))
os.makedirs(OUT_ROOT, exist_ok=True)
print("outputs ->", OUT_ROOT)
'''

ENV_REPORT = '''\
import platform, sys
import numpy, scipy, sklearn, h5py, torch

print("python          ", sys.version.split()[0], "(requirement: >= 3.11)")
print("platform        ", platform.platform())
for m in (numpy, scipy, sklearn, h5py, torch):
    print(f"{m.__name__:16s}", getattr(m, "__version__", "?"))

print("\\ncuda available  ", torch.cuda.is_available())
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"  GPU {i}: {p.name}  {p.total_memory/1e9:.1f} GB  CC {p.major}.{p.minor}")
else:
    print("  no GPU -> CPU fallback (this pipeline runs fine on CPU)")

try:
    import psutil
    print(f"\\nRAM total       {psutil.virtual_memory().total/1e9:.1f} GB")
except ImportError:
    pass
try:
    print("CPU count       ", os.cpu_count())
except Exception:
    pass
'''


def md(src):  return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(True)}
def code(src): return {"cell_type": "code", "metadata": {}, "source": src.splitlines(True),
                       "execution_count": None, "outputs": []}


def header(name, version, purpose, inputs, outputs, extra=""):
    return md(f"""# {name}

**Version:** {version} &nbsp;|&nbsp; **Track:** HackKumbh 2026 MED-01 — The Virtual Cell
&nbsp;|&nbsp; **Phase:** 1 (Stage 1 predictor)

## Purpose
{purpose}

## Dataset
Replogle et al., *Cell* (2022) genome-scale CRISPRi Perturb-seq, normalized pseudobulk release:
`K562_essential_normalized_bulk_01.h5ad` (79,766,954 B) and `rpe1_normalized_bulk_01.h5ad`
(95,350,546 B). See `configs/dataset_v1.yaml`.

## Environment
Python >= 3.11. Key dependencies: numpy, scipy, scikit-learn, h5py, torch, matplotlib.
Versions are printed by the environment cell below and should be pasted into
`docs/EXPERIMENT_LOG.md` for any run you keep.

## Random seed
`{SEED}` throughout (`virtualcell.train.set_seed`, `virtualcell.splits.make_target_splits`).

## Expected inputs
{inputs}

## Expected outputs
{outputs}

## How to run
Top to bottom in a fresh Kaggle session. No cell depends on a manual out-of-order
execution. Enable GPU in *Notebook settings* (optional — CPU works). See
`docs/KAGGLE_SETUP.md`.
{extra}""")


def build():
    nbs = {}

    # ---------------------------------------------------------------- 00
    nbs["00_environment_and_download_v1.ipynb"] = [
        header("00 — Environment and Dataset Download", "v1",
               "Detect the runtime (GPU/CUDA/RAM), record dependency versions, and obtain "
               "both official H5AD files with byte-size verification. Nothing is "
               "re-downloaded if a correct copy is already present.",
               "None (optionally an attached Kaggle Dataset holding the two `.h5ad` files).",
               "`/kaggle/working/data/*.h5ad` when downloading, plus a printed environment report."),
        md("## 1. Bootstrap"), code(BOOTSTRAP),
        md("## 2. Environment report\n\nDetect the actual accelerator rather than assuming one."),
        code(ENV_REPORT),
        md("""## 3. Obtain the datasets

Skips any file already present at the correct size, so re-running the notebook costs
nothing. Requires **Internet: On** in Notebook settings only if a file is missing."""),
        code('''\
import urllib.request

URLS = {"K562": "https://ndownloader.figshare.com/files/35780870",
        "RPE1": "https://ndownloader.figshare.com/files/35775512"}

dest = "/kaggle/working/data" if ON_KAGGLE else os.path.abspath(
    os.path.join(os.getcwd(), "..", "data"))
os.makedirs(dest, exist_ok=True)

try:
    found = find_data_dir()
    print(f"Both files already available at {found} - nothing to download.")
    dest = found
except FileNotFoundError:
    for key, url in URLS.items():
        path = os.path.join(dest, DATA_FILES[key])
        if os.path.exists(path) and os.path.getsize(path) == EXPECTED_BYTES[key]:
            print(f"ok   {DATA_FILES[key]} already correct")
            continue
        print(f"download {DATA_FILES[key]} ...")
        urllib.request.urlretrieve(url, path)
        got = os.path.getsize(path)
        status = "ok" if got == EXPECTED_BYTES[key] else "SIZE MISMATCH"
        print(f"  {status}: {got:,} bytes (expected {EXPECTED_BYTES[key]:,})")

for key in DATA_FILES:
    p = os.path.join(dest, DATA_FILES[key])
    if os.path.exists(p):
        print(f"{DATA_FILES[key]:44s} {os.path.getsize(p):>12,} B")
'''),
        md("""## 4. Integrity fingerprint

A reproducible fingerprint (size + sha256 of the first and last 1 MiB) that later
notebooks record alongside every metric, so a result can always be tied to the exact
bytes it was computed from."""),
        code('''\
from virtualcell.data import file_fingerprint

data_dir = find_data_dir()
for key, fn in DATA_FILES.items():
    print(f"{key}: {file_fingerprint(os.path.join(data_dir, fn))}")
'''),
        md("""---
### Next
`01_dataset_audit_and_eda_v1.ipynb` — do not model anything before reading that audit.
The matrix does **not** contain what a first glance suggests."""),
    ]

    # ---------------------------------------------------------------- 01
    nbs["01_dataset_audit_and_eda_v1.ipynb"] = [
        header("01 — Dataset Audit and EDA", "v1",
               "Establish what the H5AD files actually contain, from the files themselves: "
               "observation unit, the meaning of `.X`, control representation, replicate "
               "structure, data-quality defects, and cross-cell-line gene overlap. "
               "Conclusions here drive every architecture decision.",
               "Both `.h5ad` files (notebook 00).",
               "`$OUT_ROOT/<cell_line>/audit.json`, `gene_overlap.json`, and EDA figures."),
        md("## 1. Bootstrap"), code(BOOTSTRAP),
        md("""## 2. Raw structure — no assumptions

Inspect the HDF5 layout directly before any library interprets it for us."""),
        code('''\
import h5py, numpy as np
data_dir = find_data_dir()
path = os.path.join(data_dir, DATA_FILES["K562"])

with h5py.File(path, "r") as f:
    print("root keys:", list(f.keys()))
    print("obs index:", f["obs"].attrs["_index"], "| var index:", f["var"].attrs["_index"])
    print("obs columns:", [c.decode() if isinstance(c, bytes) else c
                           for c in f["obs"].attrs["column-order"]])
    print("var columns:", [c.decode() if isinstance(c, bytes) else c
                           for c in f["var"].attrs["column-order"]])
    X = f["X"]
    print(f"\\nX: shape={X.shape} dtype={X.dtype} dense={isinstance(X, h5py.Dataset)}")
    print("X[:3, :6] =\\n", X[:3, :6])
'''),
        md("""### Reading the output

Three things to notice, each of which contradicts a natural assumption:

1. **`X` is a dense float32 array with negative values centred near zero.** It is not raw
   counts and not log-normalized expression. It is already a *relative expression shift*
   against the non-targeting controls — i.e. the delta we are asked to predict.
2. **`obs` is indexed by `gene_transcript`, not by a cell barcode.** Each row is a
   pseudobulk profile for one CRISPRi perturbation, not a cell.
3. **There is no `layers`, no `raw`, and no `uns`.** There is no route back to counts from
   this file, which is what blocks the official evaluator (see
   `docs/CELL_EVAL2_COMPATIBILITY.md`)."""),
        md("## 3. Structured audit of both cell lines"),
        code('''\
from virtualcell.data import gene_overlap, load_perturbation_data
import json

datasets = {}
for key, fn in DATA_FILES.items():
    p = os.path.join(data_dir, fn)
    if not os.path.exists(p):
        print(f"skip {key}: not attached"); continue
    d = load_perturbation_data(p, key)
    datasets[key] = d
    print(f"\\n=== {key} ===")
    for k, v in d.audit.items():
        print(f"  {k:28s} {v}")
    out = os.path.join(OUT_ROOT, key); os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "audit.json"), "w") as fh:
        json.dump(d.audit | {"fingerprint": d.fingerprint}, fh, indent=2)
'''),
        md("""### Key audit findings to carry forward

- **Controls:** non-targeting rows are identified by obs name. The `core_control` boolean
  flags only a *subset* (97 of 109 in K562), so using it as "is this a control" silently
  drops 12 control replicates. We use the name.
- **Replicates:** the same gene appears with `P1`, `P2` and `P1P2` protospacer suffixes.
  These are collapsed by Ensembl id *before* splitting, so a replicate cannot straddle the
  train/validation boundary.
- **RPE1 data defect:** 253 non-finite (`inf`) cells confined to 2 genes. Those two columns
  are dropped; imputing a fold change for a gene whose control baseline is ~0 would be
  invention."""),
        code('''\
if len(datasets) == 2:
    ov = gene_overlap(datasets["K562"], datasets["RPE1"])
    print("Gene / target overlap between cell lines:")
    for k, v in ov.items():
        print(f"  {k:16s} {v}")
    print(f"\\n  shared genes as % of K562 panel: {100*ov['genes_shared']/ov['genes_a']:.1f}%")
    print(f"  shared targets as % of K562 set : {100*ov['targets_shared']/ov['targets_a']:.1f}%")
    with open(os.path.join(OUT_ROOT, "K562", "gene_overlap.json"), "w") as fh:
        json.dump(ov, fh, indent=2)
'''),
        md("""## 4. The two findings that decide the architecture

### (a) The self-knockdown dip
### (b) Most perturbations do nothing"""),
        code('''\
import numpy as np
d = datasets["K562"]
tcol = d.target_col
ok = tcol >= 0
self_delta = d.delta[np.arange(len(tcol))[ok], tcol[ok]]
rng = np.random.default_rng(0)
rand_delta = d.delta[np.arange(len(tcol))[ok], rng.integers(0, d.delta.shape[1], ok.sum())]

print(f"target's own transcript : median {np.median(self_delta):+.3f}  "
      f"frac < -0.3 = {(self_delta < -0.3).mean():.3f}")
print(f"a random transcript     : median {np.median(rand_delta):+.3f}")

pn = np.linalg.norm(d.delta, axis=1)
cn = np.linalg.norm(d.control_delta, axis=1)
null_frac = (pn <= np.percentile(cn, 95)).mean()
print(f"\\nperturbed row L2 norm median {np.median(pn):.2f} | control median {np.median(cn):.2f}")
print(f"fraction of targets indistinguishable from control noise: {null_frac:.3f}")

ev = np.linalg.svd(d.delta - d.delta.mean(0), compute_uv=False)**2
ev = np.cumsum(ev / ev.sum())
for k in (16, 32, 64, 128, 256, 512):
    print(f"  variance explained by top {k:4d} PCs: {ev[k-1]:.3f}")
'''),
        md("""**Implications.**

The own-gene dip is the most reliable target-specific signal in the data — but cell-eval2's
PDS excludes the target gene, so it cannot win Stage 1. It still earns its own scalar head.

Over half of all targets are transcriptionally silent at this depth. That is *why* naive
models collapse: predicting the perturbation mean everywhere scores well on MSE/MAE and
exactly chance (0.50) on PDS. **Select on PDS; treat MAE as a guardrail, never as the
objective.**

The response is moderately low-rank — 128 PCs for ~60% of variance — which justifies a
128-dimensional output basis, but the ablation disagreed: **k=32 matched k=128's PDS
margin while scoring markedly better on every fidelity metric, with ~100k fewer
parameters.** With only 1,439 training targets the trailing components add more noise
than signal. The variance curve suggests the basis size; the ablation decides it.
See `docs/EXPERIMENT_LOG.md`."""),
        md("## 5. EDA figures"),
        code('''\
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(2, 3, figsize=(16, 9))

ax[0,0].hist(d.delta.ravel()[::37], bins=200, color="#4C78A8")
ax[0,0].set_yscale("log"); ax[0,0].set_title("Distribution of all delta values")
ax[0,0].set_xlabel("expression shift")

ax[0,1].hist(pn, bins=80, alpha=.75, label="perturbed", color="#E45756", density=True)
ax[0,1].hist(cn, bins=40, alpha=.75, label="non-targeting", color="#54A24B", density=True)
ax[0,1].axvline(np.percentile(cn, 95), ls="--", c="k", lw=1, label="control p95")
ax[0,1].set_title("Effect magnitude: over half of targets are null")
ax[0,1].set_xlabel("row L2 norm"); ax[0,1].legend()

ax[0,2].hist(self_delta, bins=80, color="#B279A2", label="own transcript")
ax[0,2].hist(rand_delta, bins=80, alpha=.6, color="#9D9D9D", label="random transcript")
ax[0,2].set_title("Self-knockdown is the clean fingerprint")
ax[0,2].set_xlabel("delta"); ax[0,2].legend()

ax[1,0].plot(np.arange(1, 513), ev[:512], lw=2, color="#4C78A8")
ax[1,0].axvline(32, ls="--", c="r", lw=1, label="chosen basis k=32")
ax[1,0].set_title("Cumulative variance explained"); ax[1,0].set_xlabel("principal components")
ax[1,0].set_xscale("log"); ax[1,0].legend(); ax[1,0].grid(alpha=.3)

per_gene = np.abs(d.delta).mean(0)
ax[1,1].hist(np.log10(per_gene + 1e-6), bins=100, color="#F58518")
ax[1,1].set_title("Per-gene mean |delta| (log10)"); ax[1,1].set_xlabel("log10 mean |delta|")

reps = d.audit["replicate_histogram"]
ax[1,2].bar([str(k) for k in reps], list(reps.values()), color="#72B7B2")
ax[1,2].set_yscale("log"); ax[1,2].set_title("Replicates per target gene")
ax[1,2].set_xlabel("rows collapsed into one target")

plt.tight_layout()
fig_dir = os.path.join(OUT_ROOT, "figures"); os.makedirs(fig_dir, exist_ok=True)
plt.savefig(os.path.join(fig_dir, "eda_K562_v1.png"), dpi=120)
print("saved", os.path.join(fig_dir, "eda_K562_v1.png"))
plt.show()
'''),
        md("""---
### Next
`02_preprocessing_and_baselines_v1.ipynb` — features, gene-level splits, and the mandatory
baselines, which must exist before any neural model is trusted."""),
    ]

    # ---------------------------------------------------------------- 02
    nbs["02_preprocessing_and_baselines_v1.ipynb"] = [
        header("02 — Preprocessing and Mandatory Baselines", "v1",
               "Build the frozen target-gene feature space, create leakage-free "
               "target-gene-level splits, and establish all mandatory Stage 1 baselines "
               "with real measured metrics.",
               "Both `.h5ad` files; `virtualcell` package.",
               "`$OUT_ROOT/<cell_line>/{splits_v1.json,feature_space_v1.npz,"
               "baselines_v1/{metrics.json,predictions_val.npz}}`."),
        md("## 1. Bootstrap"), code(BOOTSTRAP),
        md("""## 2. Load and split

The split unit is the **target gene**, never the row. Replicates were already collapsed
during loading, which makes a sibling replicate straddling the split impossible by
construction rather than by convention."""),
        code(f'''\
import numpy as np
from virtualcell.data import load_perturbation_data
from virtualcell.splits import check_no_leakage, make_target_splits, save_splits

CELL_LINE = "K562"
SEED = {SEED}

data_dir = find_data_dir(required=(CELL_LINE,))
d = load_perturbation_data(os.path.join(data_dir, DATA_FILES[CELL_LINE]), CELL_LINE)
out_dir = os.path.join(OUT_ROOT, CELL_LINE); os.makedirs(out_dir, exist_ok=True)

splits = make_target_splits(d.target_ensg, seed=SEED)
check_no_leakage(splits)                      # raises if any gene appears in two splits
save_splits(splits, os.path.join(out_dir, "splits_v1.json"))
tr, va, te = splits["train_idx"], splits["val_idx"], splits["test_idx"]
print(f"target genes: train={{len(tr)}} val={{len(va)}} test={{len(te)}}  (disjoint, seed={{SEED}})")
print("no-leakage check passed")
'''),
        md("""## 3. Frozen target-gene features

Every feature must be computable for a gene that never appears as a perturbation in
training. That rules out a learned categorical ID embedding — the one thing that cannot
represent a completely unseen target.

| Block | Dims | Source |
|---|---|---|
| `readout_pc*` | 32 | the gene's loadings on a PCA basis of **training rows only** — its position in module space *as a readout*, which uses its column and never its own row |
| `col_*` | 5 | summary statistics of that same column |
| baseline stats | 7 | `var/{mean,std,cv,gini,clean_*}` — control-state abundance and variability |
| `is_measured` | 1 | explicit missing-ness flag |

Genes absent from the measured panel get the flag and zeroed blocks. **Nothing is filled
with a random embedding.**"""),
        code('''\
from virtualcell import features as F
import time

tcol = d.target_col
t0 = time.time()
fs, feats = F.build_features(d.delta, tcol, tr, d.gene_stats, n_components=32)
print(f"feature matrix {feats.shape} built in {time.time()-t0:.1f}s")
print(f"targets measured on the panel: {int((tcol>=0).sum())}/{len(tcol)} "
      f"({100*(tcol>=0).mean():.1f}%) - the rest degrade toward the mean profile")

np.savez_compressed(os.path.join(out_dir, "feature_space_v1.npz"),
                    basis=fs.basis, mean_profile=fs.mean_profile, mu=fs.mu, sigma=fs.sigma,
                    feature_names=np.array(fs.feature_names), target_ensg=d.target_ensg,
                    gene_ensg=d.gene_ensg, gene_symbol=d.gene_symbol)
print("cached ->", os.path.join(out_dir, "feature_space_v1.npz"))
'''),
        md("""## 4. Significant-gene mask (surrogate)

`delta_pearson_degs` needs a DEG call. cell-eval2 uses a per-cell Wilcoxon test, which this
pseudobulk file cannot support. We substitute a z-test against the **empirical null formed
by the non-targeting replicate rows**, BH-corrected at FDR <= 0.05. Read
`docs/CELL_EVAL2_COMPATIBILITY.md` §4 before quoting these numbers."""),
        code('''\
from virtualcell import metrics as M
sig = {k: M.significant_gene_mask(d.delta[i], d.control_delta, fdr=0.05)
       for k, i in (("val", va), ("test", te))}
for k in sig:
    s = sig[k].sum(1)
    print(f"{k}: median {int(np.median(s))} significant genes/target "
          f"(IQR {int(np.percentile(s,25))}-{int(np.percentile(s,75))}); "
          f"targets with >=10: {(s>=10).mean():.2f}")
'''),
        md("""## 5. The mandatory baselines

Three of MED-01's four mandatory baselines are Stage 1 predictors. The fourth, *Uniform
Random Acquisition*, is a Stage 2 acquisition baseline and is out of Phase 1 scope.

We add a fourth **diagnostic** baseline — perturbation mean plus the own-gene dip — because
it isolates exactly how much of any PDS gain is the trivial fingerprint rather than real
downstream modelling."""),
        code('''\
from virtualcell import baselines as B
import json

n_genes = d.delta.shape[1]
fitted = {
    "control_zero":              B.ZeroBaseline().fit(),
    "perturbation_mean":         B.PerturbationMeanBaseline().fit(d.delta[tr]),
    "ridge_linear":              B.RidgeLinearBaseline(alpha=10.0).fit(feats[tr], d.delta[tr]),
    "mean_plus_self_knockdown":  B.SelfKnockdownBaseline().fit(d.delta[tr], tcol[tr]),
}

results, preds = {}, {}
for name, mdl in fitted.items():
    for part, idx in (("val", va), ("test", te)):
        p = mdl.predict(n_targets=len(idx), n_genes=n_genes,
                        feats=feats[idx], target_col=tcol[idx])
        preds.setdefault(name, {})[part] = p
        results[f"{name}:{part}"] = M.evaluate(p, d.delta[idx], tcol[idx], sig[part])

hdr = f"{'baseline':28s} {'PDS':>7s} {'MAE':>8s} {'DES*':>7s} {'dPears*':>8s} {'disp':>6s}"
print(hdr); print("-" * len(hdr))
for name in fitted:
    r = results[f"{name}:val"]
    print(f"{name:28s} {r['pds_cosine']:7.4f} {r['mae']:8.4f} {r['des_surrogate']:7.4f} "
          f"{r['delta_pearson_degs']:8.4f} {r['dispersion_ratio']:6.3f}")

bl_dir = os.path.join(out_dir, "baselines_v1"); os.makedirs(bl_dir, exist_ok=True)
with open(os.path.join(bl_dir, "metrics.json"), "w") as fh:
    json.dump({"results": results, "seed": SEED, "ridge_alpha": 10.0,
               "dataset_fingerprint": d.fingerprint}, fh, indent=2, default=float)
np.savez_compressed(os.path.join(bl_dir, "predictions_val.npz"),
                    **{k: v["val"] for k, v in preds.items()}, target_ensg=d.target_ensg[va])
print("\\nsaved ->", bl_dir)
'''),
        md("""### Reading the baseline table

Two results matter more than the rest:

- **`perturbation_mean` scores ~0.50 PDS — exactly chance.** It is the collapse the problem
  statement warns about, and its MAE is *better* than most alternatives. This is the trap.
- **`mean_plus_self_knockdown` also scores ~0.50 PDS, identical to the plain mean.** Because
  PDS excludes the target gene, the own-gene trick buys nothing. Any PDS above 0.50 from
  here on is genuine downstream prediction, not a fingerprint artefact.

`ridge_linear` is a real competitor on the same frozen features and is the bar the neural
model has to clear."""),
        md("""---
### Next
`03_virtual_cell_predictor_v1.ipynb` — quick pilot, then primary GPC-RLR v1 training."""),
    ]

    # ---------------------------------------------------------------- 03
    nbs["03_virtual_cell_predictor_v1.ipynb"] = [
        header("03 — Virtual Cell Predictor (GPC-RLR v1)", "v1",
               "Train the Gene-Prior-Conditioned Residual Low-Rank Predictor: a quick pilot "
               "smoke test that validates the forward/backward pass and profiles runtime, "
               "then the primary run with early stopping and best-model restoration.",
               "Both `.h5ad` files; `virtualcell` package.",
               "`$OUT_ROOT/<cell_line>/model_v1/{gpc_rlr_v1.pt,metrics.json,"
               "training_history.json,predictions_val.npz,predictions_test.npz}`.",
               extra="""
## Model configuration
`hidden=512`, `n_blocks=2`, `dropout=0.2`, `n_components=32`, `lr=3e-4`,
`weight_decay=1e-4`, `batch_size=128`, Huber loss (delta=0.35), AdamW + cosine annealing,
`grad_clip=1.0`, early stopping patience 40, best-model restoration on, and **model
selection on validation PDS rather than validation loss** -- a measured decision, see
`docs/EXPERIMENT_LOG.md`. Full spec in
`configs/model_v1.yaml`."""),
        md("## 1. Bootstrap"), code(BOOTSTRAP),
        md("## 2. Rebuild the exact Phase 1 state\n\nSame seed, same split, same features as notebook 02."),
        code(f'''\
import numpy as np, time, json
from virtualcell import features as F, metrics as M
from virtualcell.data import load_perturbation_data
from virtualcell.splits import check_no_leakage, make_target_splits
from virtualcell.train import TrainConfig, detect_device, train_model, load_model

CELL_LINE, SEED = "K562", {SEED}
data_dir = find_data_dir(required=(CELL_LINE,))
d = load_perturbation_data(os.path.join(data_dir, DATA_FILES[CELL_LINE]), CELL_LINE)
splits = make_target_splits(d.target_ensg, seed=SEED); check_no_leakage(splits)
tr, va, te = splits["train_idx"], splits["val_idx"], splits["test_idx"]
tcol = d.target_col
fs, feats = F.build_features(d.delta, tcol, tr, d.gene_stats, n_components=32)
sig = {{k: M.significant_gene_mask(d.delta[i], d.control_delta)
       for k, i in (("val", va), ("test", te))}}

device, env = detect_device()
print("device:", device, "|", env)
out_dir = os.path.join(OUT_ROOT, CELL_LINE, "model_v1"); os.makedirs(out_dir, exist_ok=True)
'''),
        md("""## 3. Quick pilot — smoke test and profiling

12 epochs. The purpose is to prove the whole forward/backward path works and to measure
per-epoch cost **before** committing to the long run, not to produce a usable model."""),
        code('''\
import torch
pilot_cfg = TrainConfig(seed=SEED, max_epochs=12, patience=5)
t0 = time.time()
pilot, hist, meta = train_model(feats, d.delta, tcol, tr, va, fs.basis, fs.mean_profile,
                                pilot_cfg, device=device, checkpoint_path=None, verbose=True)
print(f"\\npilot: {meta['n_parameters']:,} params, {time.time()-t0:.1f}s total, "
      f"{(time.time()-t0)/max(len(hist),1):.2f}s/epoch")
p = pilot.predict_numpy(feats[va], tcol[va], device=device)
r = M.evaluate(p, d.delta[va], tcol[va], sig["val"])
print(f"pilot val PDS={r['pds_cosine']:.4f} MAE={r['mae']:.4f} "
      f"dispersion={r['dispersion_ratio']:.3f}")
assert np.isfinite(p).all(), "pilot produced non-finite predictions"
if device == "cuda":
    print(f"peak GPU memory: {torch.cuda.max_memory_allocated()/1e6:.1f} MB")
'''),
        md("""## 4. Primary v1 training

Up to 400 epochs with early stopping (patience 40) on validation Huber loss, cosine LR
annealing, gradient clipping, and best-model restoration. Both output heads are
zero-initialised, so epoch 0 emits *exactly* the Perturbation-Mean prediction — the
training curve reads directly as improvement over the baseline we must beat."""),
        code('''\
cfg = TrainConfig(seed=SEED, hidden=512, n_blocks=2, dropout=0.2, n_components=32,
                  lr=3e-4, weight_decay=1e-4, batch_size=128,
                  max_epochs=400, patience=40, loss="huber", huber_delta=0.35)
ckpt = os.path.join(out_dir, "gpc_rlr_v1.pt")
model, history, meta = train_model(feats, d.delta, tcol, tr, va, fs.basis, fs.mean_profile,
                                   cfg, device=device, checkpoint_path=ckpt, verbose=True)
print(f"\\nbest epoch {meta['best_epoch']} | val loss {meta['best_val_loss']:.6f} "
      f"| {meta['train_seconds']}s | {meta['n_parameters']:,} params")
print("checkpoint ->", ckpt)
'''),
        md("## 5. Evaluate and persist"),
        code('''\
results = {}
t0 = time.time()
for part, idx in (("val", va), ("test", te)):
    pred = model.predict_numpy(feats[idx], tcol[idx], device=device)
    results[part] = M.evaluate(pred, d.delta[idx], tcol[idx], sig[part])
    np.savez_compressed(os.path.join(out_dir, f"predictions_{part}.npz"),
                        pred=pred, true=d.delta[idx], target_ensg=d.target_ensg[idx],
                        target_symbol=d.target_symbol[idx], target_col=tcol[idx])
infer = time.time() - t0
print(f"inference for {len(va)+len(te)} targets: {infer:.2f}s "
      f"({1000*infer/(len(va)+len(te)):.2f} ms/target)\\n")
for part, r in results.items():
    print(f"{part}: PDS={r['pds_cosine']:.4f} MAE={r['mae']:.4f} "
          f"DES*={r['des_surrogate']:.4f} dPearson*={r['delta_pearson_degs']:.4f} "
          f"dispersion={r['dispersion_ratio']:.3f}")

with open(os.path.join(out_dir, "metrics.json"), "w") as fh:
    json.dump({"results": results, "meta": meta, "env": env,
               "dataset_fingerprint": d.fingerprint, "split_seed": SEED,
               "inference_seconds": infer}, fh, indent=2, default=float)
with open(os.path.join(out_dir, "training_history.json"), "w") as fh:
    json.dump(history, fh, indent=2)
'''),
        md("## 6. Checkpoint round-trip\n\nAn unverified loader is a liability in a live demo."),
        code('''\
reloaded = load_model(ckpt, device=device)
a = model.predict_numpy(feats[va], tcol[va], device=device)
b = reloaded.predict_numpy(feats[va], tcol[va], device=device)
assert np.allclose(a, b, atol=1e-6), "checkpoint round-trip changed the predictions"
print(f"checkpoint reload verified: max abs difference {np.abs(a-b).max():.2e}")
'''),
        md("## 7. Training curve"),
        code('''\
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ep = [h["epoch"] for h in history]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
ax[0].plot(ep, [h["train_loss"] for h in history], label="train")
ax[0].plot(ep, [h["val_loss"] for h in history], label="validation")
ax[0].axvline(meta["best_epoch"], ls="--", c="r", lw=1, label=f"best (ep {meta['best_epoch']})")
ax[0].set_xlabel("epoch"); ax[0].set_ylabel("Huber loss"); ax[0].legend(); ax[0].grid(alpha=.3)
ax[0].set_title("GPC-RLR v1 training (epoch 0 = Perturbation-Mean)")
ax[1].plot(ep, [h["lr"] for h in history], c="#F58518")
ax[1].set_xlabel("epoch"); ax[1].set_ylabel("learning rate"); ax[1].grid(alpha=.3)
ax[1].set_title("Cosine annealing schedule")
plt.tight_layout()
fd = os.path.join(OUT_ROOT, "figures"); os.makedirs(fd, exist_ok=True)
plt.savefig(os.path.join(fd, "training_curve_v1.png"), dpi=120); plt.show()
'''),
        md("""---
### Next
`04_model_evaluation_and_diagnostics_v1.ipynb` — Stage 1 gate checks against every
mandatory baseline, the collapse test, per-target diagnostics and ablations."""),
    ]

    # ---------------------------------------------------------------- 04
    nbs["04_model_evaluation_and_diagnostics_v1.ipynb"] = [
        header("04 — Model Evaluation and Diagnostics", "v1",
               "Decide whether GPC-RLR v1 passes the Stage 1 gates: beat Perturbation-Mean "
               "on PDS, beat Ridge-Linear, and demonstrably not collapse to the average "
               "response. Plus per-target error analysis and feature-block ablations.",
               "`$OUT_ROOT/<cell_line>/model_v1/gpc_rlr_v1.pt` (notebook 03); both `.h5ad`.",
               "Comparison table, diagnostic figures, `stage1_gates.json`."),
        md("## 1. Bootstrap"), code(BOOTSTRAP),
        md("## 2. Rebuild state and load every predictor"),
        code(f'''\
import numpy as np, json, time
from virtualcell import baselines as B, features as F, metrics as M
from virtualcell.data import load_perturbation_data
from virtualcell.splits import make_target_splits
from virtualcell.train import detect_device, load_model

CELL_LINE, SEED = "K562", {SEED}
data_dir = find_data_dir(required=(CELL_LINE,))
d = load_perturbation_data(os.path.join(data_dir, DATA_FILES[CELL_LINE]), CELL_LINE)
splits = make_target_splits(d.target_ensg, seed=SEED)
tr, va, te = splits["train_idx"], splits["val_idx"], splits["test_idx"]
tcol = d.target_col
fs, feats = F.build_features(d.delta, tcol, tr, d.gene_stats, n_components=32)
sig = {{k: M.significant_gene_mask(d.delta[i], d.control_delta)
       for k, i in (("val", va), ("test", te))}}
device, env = detect_device()

model_dir = os.path.join(OUT_ROOT, CELL_LINE, "model_v1")
ckpt = os.path.join(model_dir, "gpc_rlr_v1.pt")
if not os.path.exists(ckpt):
    raise FileNotFoundError(f"No checkpoint at {{ckpt}} - run notebook 03 first.")
model = load_model(ckpt, device=device)
print("loaded", ckpt)
'''),
        code('''\
n_genes = d.delta.shape[1]
predictors = {
    "control_zero":             B.ZeroBaseline().fit(),
    "perturbation_mean":        B.PerturbationMeanBaseline().fit(d.delta[tr]),
    "ridge_linear":             B.RidgeLinearBaseline(alpha=10.0).fit(feats[tr], d.delta[tr]),
    "mean_plus_self_knockdown": B.SelfKnockdownBaseline().fit(d.delta[tr], tcol[tr]),
}
P, results = {}, {}
for name, mdl in predictors.items():
    for part, idx in (("val", va), ("test", te)):
        P.setdefault(name, {})[part] = mdl.predict(
            n_targets=len(idx), n_genes=n_genes, feats=feats[idx], target_col=tcol[idx])
for part, idx in (("val", va), ("test", te)):
    P.setdefault("gpc_rlr_v1", {})[part] = model.predict_numpy(feats[idx], tcol[idx], device=device)
for name in P:
    for part, idx in (("val", va), ("test", te)):
        results[f"{name}:{part}"] = M.evaluate(P[name][part], d.delta[idx], tcol[idx], sig[part])
print("evaluated", len(P), "predictors on validation and internal test")
'''),
        md("## 3. Comparison table"),
        code('''\
rows = ["control_zero", "perturbation_mean", "mean_plus_self_knockdown",
        "ridge_linear", "gpc_rlr_v1"]
for part in ("val", "test"):
    print(f"\\n=== {part.upper()} (held-out target genes) ===")
    hdr = (f"{'predictor':28s} {'PDS':>7s} {'PDS-l2':>7s} {'MAE':>8s} {'MSE':>8s} "
           f"{'DES*':>7s} {'dPears*':>8s} {'disp':>6s}")
    print(hdr); print("-" * len(hdr))
    for n in rows:
        r = results[f"{n}:{part}"]
        print(f"{n:28s} {r['pds_cosine']:7.4f} {r['pds_l2']:7.4f} {r['mae']:8.4f} "
              f"{r['mse']:8.4f} {r['des_surrogate']:7.4f} {r['delta_pearson_degs']:8.4f} "
              f"{r['dispersion_ratio']:6.3f}")
print("\\n* DES and delta-Pearson use a surrogate DEG null - see docs/CELL_EVAL2_COMPATIBILITY.md")
'''),
        md("""## 4. Stage 1 gates

MED-01 states a hard disqualifier: *"A model that collapses to the dataset average and
fails to beat Perturbation-Mean on PDS fails Stage 1."*"""),
        code('''\
m  = results["gpc_rlr_v1:val"]
pm = results["perturbation_mean:val"]
rl = results["ridge_linear:val"]
gates = {
  "beats_perturbation_mean_on_pds": bool(m["pds_cosine"] > pm["pds_cosine"]),
  "beats_ridge_linear_on_pds":      bool(m["pds_cosine"] > rl["pds_cosine"]),
  "beats_ridge_linear_on_mae":      bool(m["mae"] < rl["mae"]),
  "not_collapsed_to_average":       bool(m["dispersion_ratio"] > 0.10),
  "pds_above_chance":               bool(m["pds_cosine"] > 0.50),
}
for k, v in gates.items():
    print(f"  [{'PASS' if v else 'FAIL'}] {k}")
print(f"\\nPDS  {m['pds_cosine']:.4f}  vs mean {pm['pds_cosine']:.4f}  vs ridge {rl['pds_cosine']:.4f}")
print(f"MAE  {m['mae']:.4f}  vs mean {pm['mae']:.4f}  vs ridge {rl['mae']:.4f}")
print(f"\\nSTAGE 1 VERDICT: {'ALL GATES PASS' if all(gates.values()) else 'GATES FAILED'}")
with open(os.path.join(model_dir, "stage1_gates.json"), "w") as fh:
    json.dump({"gates": gates, "val": m, "perturbation_mean": pm, "ridge_linear": rl},
              fh, indent=2, default=float)
'''),
        md("""## 5. Collapse diagnostic

The explicit check the problem statement demands. If the model emitted one vector for every
target, `dispersion_ratio` would be ~0 and the pairwise cosine between predictions ~1.0."""),
        code('''\
pred = P["gpc_rlr_v1"]["val"]
for name in ("perturbation_mean", "ridge_linear", "gpc_rlr_v1"):
    div = M.prediction_diversity(P[name]["val"])
    print(f"{name:20s} dispersion={div['dispersion_ratio']:.4f} "
          f"mean pairwise cosine={div['mean_pairwise_cosine']:.4f}")
true_div = M.prediction_diversity(d.delta[va])
print(f"{'GROUND TRUTH':20s} dispersion={true_div['dispersion_ratio']:.4f} "
      f"mean pairwise cosine={true_div['mean_pairwise_cosine']:.4f}")
print("\\nA collapsed model shows dispersion ~ 0 and pairwise cosine ~ 1.")
'''),
        md("## 6. Per-target error analysis"),
        code('''\
per_pds = M.perturbation_discrimination_score(pred, d.delta[va], tcol[va])["per_perturbation"]
eff = np.linalg.norm(d.delta[va], axis=1)
err = np.abs(pred - d.delta[va]).mean(1)
order = np.argsort(-per_pds)
sym = d.target_symbol[va]

print("best-predicted held-out targets:")
for i in order[:10]:
    print(f"  {sym[i]:12s} PDS={per_pds[i]:.4f}  effect norm={eff[i]:6.2f}  MAE={err[i]:.4f}")
print("\\nworst-predicted held-out targets:")
for i in order[-10:]:
    print(f"  {sym[i]:12s} PDS={per_pds[i]:.4f}  effect norm={eff[i]:6.2f}  MAE={err[i]:.4f}")

strong = eff > np.percentile(eff, 75)
print(f"\\nmean PDS on the 25% strongest-effect targets : {per_pds[strong].mean():.4f}")
print(f"mean PDS on the rest (near-null targets)     : {per_pds[~strong].mean():.4f}")
print(f"Spearman(effect size, per-target PDS)        : "
      f"{__import__('scipy.stats', fromlist=['x']).spearmanr(eff, per_pds).statistic:.4f}")
'''),
        md("""**This is the headline diagnostic for Stage 2.** Per-target PDS tracks effect
size: strong perturbations are predicted well, near-null ones are not. Error is therefore
*predictable from the input*, which is exactly the structure an acquisition function can
exploit — and a warning that uncertainty estimates must not simply rediscover effect
size."""),
        md("## 7. Diagnostic figures"),
        code('''\
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(2, 2, figsize=(13, 9))

for n, c in (("perturbation_mean", "#9D9D9D"), ("ridge_linear", "#F58518"),
             ("gpc_rlr_v1", "#4C78A8")):
    pp = M.perturbation_discrimination_score(P[n]["val"], d.delta[va], tcol[va])["per_perturbation"]
    ax[0,0].hist(pp, bins=40, alpha=.6, label=f"{n} ({pp.mean():.3f})", color=c)
ax[0,0].axvline(.5, ls="--", c="k", lw=1, label="chance")
ax[0,0].set_xlabel("per-target PDS"); ax[0,0].legend(fontsize=8)
ax[0,0].set_title("PDS distribution over held-out targets")

ax[0,1].scatter(eff, per_pds, s=12, alpha=.5, c="#4C78A8")
ax[0,1].axhline(.5, ls="--", c="k", lw=1)
ax[0,1].set_xlabel("true effect size (L2 norm)"); ax[0,1].set_ylabel("per-target PDS")
ax[0,1].set_title("Strong perturbations are the predictable ones")

sl = slice(0, 4000)
ax[1,0].scatter(d.delta[va][:, sl].ravel()[::53], pred[:, sl].ravel()[::53],
                s=1, alpha=.08, c="#4C78A8")
lim = 2.5
ax[1,0].plot([-lim, lim], [-lim, lim], "r--", lw=1)
ax[1,0].set_xlim(-lim, lim); ax[1,0].set_ylim(-lim, lim)
ax[1,0].set_xlabel("true delta"); ax[1,0].set_ylabel("predicted delta")
ax[1,0].set_title("Gene-level calibration")

names = ["mean", "ridge", "GPC-RLR"]
vals = [results[f"{k}:val"]["pds_cosine"] for k in
        ("perturbation_mean", "ridge_linear", "gpc_rlr_v1")]
bars = ax[1,1].bar(names, vals, color=["#9D9D9D", "#F58518", "#4C78A8"])
ax[1,1].axhline(.5, ls="--", c="k", lw=1, label="chance")
ax[1,1].set_ylabel("PDS (cosine, target excluded)"); ax[1,1].set_ylim(.45, max(vals) + .05)
ax[1,1].legend(); ax[1,1].set_title("Stage 1 headline metric")
for b, v in zip(bars, vals):
    ax[1,1].text(b.get_x() + b.get_width()/2, v + .003, f"{v:.4f}", ha="center", fontsize=9)

plt.tight_layout()
fd = os.path.join(OUT_ROOT, "figures"); os.makedirs(fd, exist_ok=True)
plt.savefig(os.path.join(fd, "diagnostics_v1.png"), dpi=120); plt.show()
'''),
        md("""## 8. Ablations

Run from the command line so each ablation gets its own clean output directory and registry
row:

```bash
python scripts/run_phase1.py --cell-line K562 --ablate readout_pc      --tag _ab_nopc
python scripts/run_phase1.py --cell-line K562 --ablate baseline_stats  --tag _ab_nobase
python scripts/run_phase1.py --cell-line K562 --loss mse               --tag _mse
python scripts/run_phase1.py --cell-line K562 --n-components 32        --tag _k32
python scripts/run_phase1.py --cell-line RPE1                 # cross-cell-line transfer
```

Results land in `experiments/experiment_registry.csv`. The measured outcomes are tabulated
in `docs/PHASE_1_COMPLETION_REPORT.md`."""),
        code('''\
import csv
reg = os.path.abspath(os.path.join(os.getcwd(), "..", "experiments", "experiment_registry.csv"))
if os.path.exists(reg):
    with open(reg) as fh:
        for row in csv.DictReader(fh):
            if row["model"] == "gpc_rlr_v1":
                print(f"{row['run_id']:52s} PDS={row['pds_cosine']:>7s} "
                      f"MAE={row['mae']:>8s} disp={row['dispersion_ratio']:>6s}")
else:
    print("No registry yet - run scripts/run_phase1.py to populate it.")
'''),
        md("""---
### Phase 1 ends here

Stage 2 (uncertainty estimation, the Oracle loop, acquisition policies and the dashboard)
is **not** started. Proposal in `docs/RESEARCH_AND_ARCHITECTURE_DECISIONS.md` and
`docs/PHASE_1_COMPLETION_REPORT.md` §12, pending review."""),
    ]

    return nbs


def main():
    os.makedirs(NB_DIR, exist_ok=True)
    meta = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    }
    written = []
    from notebooks_phase2 import build_phase2
    all_nbs = {**build(), **build_phase2(md, code, header, BOOTSTRAP)}
    for fn, cells in all_nbs.items():
        for i, c in enumerate(cells):          # nbformat 4.5 requires a per-cell id
            c["id"] = f"c{i:03d}"
        nb = {"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 5}
        path = os.path.join(NB_DIR, fn)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(nb, fh, indent=1, ensure_ascii=False)
        written.append(path)
        print(f"wrote {fn} ({len(cells)} cells)")

    try:
        import nbformat
        for p in written:
            nbformat.validate(nbformat.read(p, as_version=4))
            print(f"  nbformat OK  {os.path.basename(p)}")
    except ImportError:
        print("\nnbformat not installed - skipping validation (pip install nbformat)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
