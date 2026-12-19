# The prior GNN: GO + STRING as a graph, and what it is actually worth

**Status: built, measured, and NOT shipped as the Stage 1 model.** It is a scientific
result and an ensemble candidate, not a replacement for `vcnext`. The reasons are below and
every number is reproducible from `outputs/vcnext/scripts/28_prior_features.py` and
`outputs/vcnext/scripts/29_gnn.py`.

---

## 1. Why this was built

The MED-01 handbook names the frozen priors a solution may use: *"Gene Ontology (GO)
annotations, STRING protein-protein interaction graphs, Harmonizome similarity matrices,
NCBI Gene text embeddings, or precomputed ESM2."* Until now this project used **none of
them**. `phase26/27/30` read the readout panel's geometry; `vcnext` reads the other Replogle
screen. The paired screen is not on the approved list — that is a real judging exposure, and
closing it was the point.

GO says what a gene **is**. STRING says how it **interacts**. Both are frozen external
annotations containing no Replogle measurement, so nothing here can leak.

## 2. The graph (script 28)

| | |
|---|---|
| Sources | STRING v12 human links + aliases, `goa_human.gaf`, `go-basic.obo` (144 MB) |
| Nodes | 16,213 — both screens' targets ∪ panel genes ∪ their 1-hop STRING ring |
| Edges | 233,357 undirected at `combined_score ≥ 700`, mean degree 28.8 |
| Connectivity | largest component 14,724 (**90.8%**), 1,368 singletons |
| GO | 10,681 terms kept of 20,684 seen, 472,711 annotations, median 19 per gene |

Identifiers join through Ensembl gene ids only — `ENSP → ENSG` via STRING's own aliases
file — because `docs/DATASET_AUDIT_REPORT.md` §9 is explicit that symbol joins fail on this
data.

**GO true-path propagation is not optional.** A gene annotated to a specific term is
implicitly annotated to every ancestor. Applying the `is_a` + `part_of` closure takes
annotations from 168,639 to 472,711 and median terms per gene from 7 to 19. Without it two
genes on sibling terms share no feature at all.

**IEA evidence is cheap to drop.** Excluding electronically-inferred annotations costs only
8% of propagated annotations (472,711 → 433,285). The higher-quality variant is available
at almost no coverage cost.

### Coverage — the number that justified training anything

| line | targets | with a STRING edge | with GO | both | neither |
|---|---|---|---|---|---|
| K562 | 2,057 | 1,991 (97%) | 1,958 (95%) | 1,920 (93%) | 28 |
| RPE1 | 2,393 | 2,299 (96%) | 2,272 (95%) | 2,214 (93%) | 36 |

**The off-panel reach is the jury-facing result.** 189 K562 / 286 RPE1 targets are not
readout columns (`target_col < 0`), so every other model in this repo predicts them as the
mean and *cannot do otherwise*. STRING reaches **147 of 189 (78%)** and **238 of 286 (83%)**;
GO covers 144 / 235. Those targets get a real representation for the first time.

## 3. The model (`src/vcnext/gnn.py`)

- **No per-node embedding table.** A held-out target's embedding would never receive a
  gradient. Every feature is a *function* of frozen annotations, which is what lets the
  forward pass generalise to an unseen knockdown.
- **Features**: TF-IDF + SVD of the GO matrix (256), the adjacency's spectral embedding
  (64), log degree and log weighted degree. TF-IDF matters because propagated term sizes
  span three orders of magnitude.
- **2 layers**, symmetrically normalised `D^-1/2 (A+I) D^-1/2`, residual + LayerNorm,
  dropout 0.3, hidden 128. Two hops because the giant component is 90.8% connected at mean
  degree 28.8; deeper oversmooths toward the component average, which *is* the training
  mean — the exact failure the fixed 10-NN co-expression prior hit in
  `DATASET_AUDIT_REPORT.md` §8 (cosine 0.199 vs 0.235 for the global mean).
- **Low-rank head**: predicts 64 coefficients in the orthonormal basis of the centred
  training deltas, so `pred = mean + c @ V`. A dense head would be 2.2M parameters on 926
  training targets.
- **Loss in coefficient space.** `V` is orthonormal, so squared error and cosine in 64
  dimensions *equal* squared error and cosine in 8,563 on the centred residual. Not an
  approximation — it cut per-epoch cost ~7x.
- **Plain `torch.sparse.mm`**, no PyTorch Geometric. The graph is fixed, so each layer is
  one sparse matmul.
- The on-target dip is zeroed in the training residual and restored analytically at predict
  time, exactly as `model.py` and `gene_gain` do.

Selection discipline: `train` fits weights, basis, mean and dip; `val` picks the stopping
epoch, the amplitude gain and the blend weight; `dev` is read once for reporting.

### Two selection rules that had to be corrected

Both were caught by out-of-sample replication, and both are recorded because the first
version of each *looked* like a result.

1. **The amplitude gain cannot be selected at the MAE boundary.** Maximising val PDS subject
   to `val MAE ≤ Perturbation-Mean's` picked K562 g=4.0 at a margin of **0.0007** — and it
   did not hold: dev MAE 0.11273 against the mean's 0.11260. The same lesson
   `scripts/16_gain_replication.py` taught when it rejected K562's 1.55. The rule now adds
   `val MAE(g) ≤ val MAE(g=1)`: amplification is allowed only while it is still free. The
   MAE curve in `g` is U-shaped, so such a region exists; the rule stops at its far edge.
2. **A blend must clear a noise floor.** RPE1's val cosine curve is flat — 0.6825 at w=0, a
   dip to 0.6757, then 0.6833 at w=0.9. An unguarded argmax picked w=0.9 on a **+0.0008**
   margin and failed out of sample, 0.6922 → 0.6587 on dev. Blends must now beat w=0 on val
   by ≥ 0.005. K562's margin is +0.0083 and holds.

## 4. Results (dev, 3 seeds averaged, the repo's own evaluator)

### K562

| model | PDS cos | PDS L1 | MAE | DES | Δ-Pearson | dispersion |
|---|---|---|---|---|---|---|
| **gnn** (GO + STRING) | **0.7578** | **0.5772** | **0.1080** | 0.7588 | 0.5008 | 2.38 |
| mlp (GO alone, no graph) | 0.7064 | 0.5785 | 0.1086 | 0.7705 | 0.5059 | 2.23 |
| gnn_nogo (graph alone) | 0.5819 | 0.5520 | 0.1088 | 0.7926 | 0.5170 | 1.05 |
| Perturbation-Mean | 0.5000 | 0.5000 | 0.1126 | 0.7603 | 0.4485 | 0.00 |
| Ridge-Linear | 0.5667 | 0.5379 | 0.1130 | 0.7481 | 0.4477 | 1.04 |
| vcnext (shipped) | 0.8021 | 0.7049 | 0.1099 | 0.8152 | 0.6199 | 2.47 |

### RPE1

| model | PDS cos | PDS L1 | MAE | DES | Δ-Pearson | dispersion |
|---|---|---|---|---|---|---|
| **gnn** | **0.6447** | **0.5958** | **0.1553** | 0.7774 | 0.5701 | 0.97 |
| mlp | 0.6356 | 0.5987 | 0.1603 | 0.7670 | 0.5684 | 1.22 |
| gnn_nogo | 0.5305 | 0.5326 | 0.1567 | 0.8023 | 0.6169 | 0.45 |
| Perturbation-Mean | 0.5000 | 0.5000 | 0.1612 | 0.7957 | 0.6075 | 0.00 |
| Ridge-Linear | 0.5274 | 0.5381 | 0.1606 | 0.7797 | 0.5916 | 0.54 |
| vcnext (shipped) | 0.6922 | 0.6804 | 0.1536 | 0.7980 | 0.6381 | 1.20 |

The GNN clears **all four dev gates on both lines**: it beats Perturbation-Mean on PDS-L1,
PDS-cosine and MAE, and beats Ridge-Linear on PDS-L1. `gnn_nogo` is the one arm that fails
a gate (RPE1 Ridge PDS-L1).

## 5. The three questions this had to answer

### Q1 — Does it beat the mandatory baselines? **Yes, on both lines, on every gate.**

With **zero expression input**. Worth stating plainly: the donor-free control measured
earlier in this project reached 0.57739 PDS-L1 using the readout panel's own expression
geometry. The GNN reaches **0.5772 (K562) / 0.5958 (RPE1) using no expression at all** —
only GO terms and a protein interaction graph. That is the result to present.

### Q2 — Does the GRAPH do anything? **Largely no. This is an annotation model.**

| | K562 | RPE1 |
|---|---|---|
| graph is worth (gnn − mlp), PDS-L1 | **−0.0013** | **−0.0029** |
| graph is worth (gnn − mlp), PDS-cosine | **+0.0514** | **+0.0091** |
| GO is worth (gnn − gnn_nogo), PDS-L1 | +0.0252 | +0.0632 |
| GO is worth (gnn − gnn_nogo), PDS-cosine | +0.1759 | +0.1142 |
| error correlation, gnn vs mlp | 0.967 | 0.921 |

Message passing is **negative on PDS-L1 on both lines** and positive on PDS-cosine only
(+0.051 on K562; +0.009 on RPE1 is inside the noise). GO features carry 3–20× more. The
errors of the GNN and of the graph-free MLP correlate at 0.92–0.97.

**So the honest headline is "GO annotations predict knockdown response", not "a GNN does".**
This is exactly what the three-arm ablation was built to detect, and it is reported rather
than buried. Anyone presenting a GNN on this task without a zero-hop control has not
established that their graph does anything.

### Q3 — Are its errors decorrelated from `vcnext`'s? **Partly — enough to help one line.**

| | K562 | RPE1 |
|---|---|---|
| gnn vs vcnext | 0.786 | 0.777 |
| vcnext vs Perturbation-Mean | 0.736 | 0.745 |
| *(bilinear vs vcnext, the rejected model)* | *0.890* | *0.901* |

Lower than the bilinear's 0.89/0.90, which is why this one was not discarded outright. The
blend is a genuine, replicating improvement on **K562 only**, and it is metric-dependent:

| K562, w = 0.4 | vcnext | vcnext + gnn | change |
|---|---|---|---|
| PDS cosine | 0.8021 | **0.8087** | **+0.0066** |
| MAE | 0.1099 | **0.1036** | **−0.0063** (−5.7%) |
| DES | 0.8152 | **0.8284** | **+0.0132** |
| Δ-Pearson | 0.6199 | **0.6443** | **+0.0244** |
| PDS-L1 | 0.7049 | 0.6617 | **−0.0432** |

Four of five metrics improve; PDS-L1 pays for it. On RPE1 the blend does not clear the
noise floor and `w = 0` is selected.

## 6. Decision

**Stage 1 ships `vcnext` unchanged.** The blend is not adopted, for two stated reasons:

1. It costs **−0.0432 PDS-L1 on K562**, and PDS-L1 is the metric the published baselines
   (AdaPert, TxPert, MorPH) report and the `pds` profile scores. Trading it for +0.0066
   cosine is not a trade this project should make silently.
2. It is validated on **one split seed**. Everything else shipped here cleared 5/5 seeds
   (`scripts/16`). The blend has not had that test, and the two selection rules above are
   both cases where a one-split result did not survive contact with a second partition.

What the GNN *is* for:

- **A handbook-compliance answer.** The approved frozen priors are now used, measured, and
  documented, with a model that beats both mandatory baselines on them alone.
- **The off-panel argument.** 78% / 83% of targets no other model in this repo can represent.
- **A reported negative on the GNN hypothesis**, with the ablation that establishes it.

## 7. After you pull

The 144 MB of priors and the 155 MB cache are gitignored (`data/`, `*.npz`). To reproduce:

```sh
mkdir -p outputs/vcnext/data/priors && cd outputs/vcnext/data/priors
curl -LO https://stringdb-downloads.org/download/protein.links.v12.0/9606.protein.links.v12.0.txt.gz
curl -LO https://stringdb-downloads.org/download/protein.aliases.v12.0/9606.protein.aliases.v12.0.txt.gz
curl -LO https://current.geneontology.org/annotations/goa_human.gaf.gz
curl -LO https://current.geneontology.org/ontology/go-basic.obo
cd ../.. && python3 scripts/28_prior_features.py && python3 scripts/29_gnn.py
```

Script 28 takes ~50 s and writes `outputs/prior_features_audit.json`. Script 29 takes ~20 min
on 6 CPU threads and writes `outputs/gnn.json`. No GPU, no PyTorch Geometric. Nothing in the
inference registry, the backend or the frontend changed, so the dashboard is unaffected.
