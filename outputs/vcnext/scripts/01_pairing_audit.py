"""How much of each cell line's target list and gene panel is shared with the other?

This decides whether paired-screen transfer is a real feature or a curiosity.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vcnext import compat

K = compat.load("K562")
R = compat.load("RPE1")

out = {}
for name, a, b in (("K562", K, R), ("RPE1", R, K)):
    panel = np.intersect1d(a.gene_ensg, b.gene_ensg)
    tgt = np.intersect1d(a.target_key, b.target_key)
    # how many of a's targets are measurable readouts on the shared panel
    on_shared = np.isin(a.target_ensg, panel)
    out[name] = {
        "n_targets": int(len(a.target_key)),
        "n_genes": int(len(a.gene_ensg)),
        "shared_panel_genes": int(len(panel)),
        "shared_panel_frac": round(len(panel) / len(a.gene_ensg), 4),
        "targets_also_in_other": int(len(tgt)),
        "targets_also_in_other_frac": round(len(tgt) / len(a.target_key), 4),
        "targets_on_shared_panel_frac": round(float(on_shared.mean()), 4),
        "fingerprint": a.fingerprint,
    }

# direct agreement of paired responses on the shared panel
panel = np.intersect1d(K.gene_ensg, R.gene_ensg)
ki = {g: i for i, g in enumerate(K.gene_ensg)}
ri = {g: i for i, g in enumerate(R.gene_ensg)}
kcols = np.array([ki[g] for g in panel]); rcols = np.array([ri[g] for g in panel])
shared_t = np.intersect1d(K.target_key, R.target_key)
kt = {t: i for i, t in enumerate(K.target_key)}; rt = {t: i for i, t in enumerate(R.target_key)}
krows = np.array([kt[t] for t in shared_t]); rrows = np.array([rt[t] for t in shared_t])

A = K.delta[np.ix_(krows, kcols)].astype(np.float64)
B = R.delta[np.ix_(rrows, rcols)].astype(np.float64)
# mask each target's own transcript in both
pe = {g: j for j, g in enumerate(panel)}
for n, t in enumerate(shared_t):
    j = pe.get(K.target_ensg[krows[n]], -1)
    if j >= 0:
        A[n, j] = 0.0; B[n, j] = 0.0

def cos(x, y):
    return (x * y).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1) + 1e-12)

diag = cos(A, B)
# null: same rows against a permutation of the other line
rng = np.random.default_rng(0)
perm = rng.permutation(len(B))
null = cos(A, B[perm])
floorK = np.percentile(np.linalg.norm(K.control_delta[:, kcols], axis=1), 95)
floorR = np.percentile(np.linalg.norm(R.control_delta[:, rcols], axis=1), 95)
strong = (np.linalg.norm(A, axis=1) > floorK) & (np.linalg.norm(B, axis=1) > floorR)

out["pairing"] = {
    "n_paired_targets": int(len(shared_t)),
    "n_shared_panel": int(len(panel)),
    "mean_cosine_same_gene": round(float(diag.mean()), 4),
    "median_cosine_same_gene": round(float(np.median(diag)), 4),
    "mean_cosine_permuted": round(float(null.mean()), 4),
    "frac_both_above_floor": round(float(strong.mean()), 4),
    "mean_cosine_same_gene_strong": round(float(diag[strong].mean()), 4),
    "mean_cosine_permuted_strong": round(float(null[strong].mean()), 4),
}
os.makedirs("outputs", exist_ok=True)
json.dump(out, open("outputs/pairing_audit.json", "w"), indent=2)
print(json.dumps(out, indent=2))
