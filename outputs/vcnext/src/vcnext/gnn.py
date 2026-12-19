"""A graph neural network over STRING, with GO as node attributes.

WHAT MAKES THIS DIFFERENT FROM EVERY OTHER MODEL IN THIS PROJECT. `phase26/27/30` and
`vcnext` all read MEASURED EXPRESSION: the readout panel's geometry, or the other Replogle
screen. This model reads none. Every input is a frozen external annotation -- the STRING
interaction graph and GO term membership -- so a target it has never seen still gets a real
representation rather than the training mean. That is the whole point, and it is why the
honest comparison is against Perturbation-Mean and the donor-free level, not against
`vcnext`, which has the paired screen.

WHY NO PER-NODE EMBEDDING TABLE. The obvious thing to put on a graph is a learned embedding
per node. It cannot work here: a held-out target's embedding would never have received a
gradient, so the model would fall back to noise on exactly the rows it has to predict.
Every feature is therefore a FUNCTION of frozen annotations, which is what lets the forward
pass generalise to an unseen knockdown.

WHY A LOW-RANK OUTPUT BASIS. The panel is ~8.5k genes and `train` is 926 targets (K562, the
45% partition). A dense head would be 2.2M parameters fitted on 926 examples. Instead the
head predicts coefficients in the orthonormal basis of the CENTRED training deltas -- 64
numbers -- and the prediction is `mean + c @ V`. Because `V` is orthonormal, squared error
and cosine in coefficient space equal squared error and cosine in gene space on the centred
part, so nothing is distorted by working in the small space.

WHY TWO LAYERS. STRING at the 700 cut has mean degree 28.8 and a 90.8%-connected giant
component (`outputs/prior_features_audit.json`), so two hops already reach most of it.
Deeper stacks oversmooth: every node converges on the component average, which is the
training mean -- the exact failure the fixed-neighbour-average co-expression prior hit in
`docs/DATASET_AUDIT_REPORT.md` §8 (cosine 0.199 at 10-NN against 0.235 for the global mean).
A GNN avoids that by LEARNING the mixing instead of fixing it, but only if it stays shallow
and keeps a residual path to the node's own features.

WHY PLAIN `torch.sparse.mm` AND NOT PyTorch Geometric. The graph is fixed, so the
symmetrically normalised adjacency is built once as a sparse tensor and every layer is one
sparse matmul. That is the entire message-passing machinery for a GCN, and it avoids adding
a dependency before the live stage. PyG remains on the approved stack if a later variant
needs attention or sampling.

NO LEAKAGE. GO and STRING contain no Replogle measurement. The output basis, the fitted
mean, the on-target dip and the feature standardisation all come from `train` alone; `val`
selects the stopping point; `dev` and `final` are never read during fitting.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------- features
def go_reduced(go: sp.csr_matrix, dim: int = 256, seed: int = 0) -> np.ndarray:
    """TF-IDF over GO terms, then a truncated SVD.

    TF-IDF because term sizes span three orders of magnitude after true-path propagation:
    "biological process" is on nearly every gene and carries no information, while a
    20-gene term is highly specific. Down-weighting by document frequency is what stops the
    near-root terms from dominating the leading singular directions.
    """
    df = np.asarray((go > 0).sum(0)).ravel().astype(np.float64)
    idf = np.log((go.shape[0] + 1.0) / (df + 1.0)) + 1.0
    X = go.astype(np.float64) @ sp.diags(idf)
    norm = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel())
    norm[norm == 0] = 1.0
    X = sp.diags(1.0 / norm) @ X
    dim = int(min(dim, min(X.shape) - 2))
    from scipy.sparse.linalg import svds
    rng = np.random.default_rng(seed)
    v0 = rng.standard_normal(min(X.shape))
    u, s, _ = svds(X.tocsc(), k=dim, v0=v0)
    order = np.argsort(-s)
    return (u[:, order] * s[order]).astype(np.float32)


def node_features(graph, *, go_dim: int = 256, use_spectral: bool = True,
                  use_go: bool = True, use_degree: bool = True,
                  seed: int = 0) -> np.ndarray:
    """Dense node features: reduced GO, the spectral embedding, and log degrees."""
    blocks = []
    if use_go:
        blocks.append(go_reduced(graph.go, go_dim, seed))
    if use_spectral:
        blocks.append(graph.embedding)
    if use_degree:
        blocks.append(np.log1p(graph.degree.astype(np.float32))[:, None])
        blocks.append(np.log1p(graph.weighted_degree.astype(np.float32))[:, None])
    X = np.concatenate(blocks, axis=1).astype(np.float32)
    # Standardise per column. Fitted over ALL nodes, not just train targets: the features
    # are frozen annotations carrying no label, so this is not a leak.
    mu = X.mean(0, keepdims=True)
    sd = X.std(0, keepdims=True)
    sd[sd < 1e-6] = 1.0
    return (X - mu) / sd


def normalised_adjacency(graph, *, self_loops: bool = True) -> torch.Tensor:
    """`D^-1/2 (A + I) D^-1/2` as a sparse COO tensor.

    Symmetric normalisation is not cosmetic here: degree runs from 0 to 766 with p50 = 13,
    so unnormalised summing would let a handful of hubs set every neighbour's
    representation.
    """
    n = len(graph.nodes)
    r, c = graph.edge_index
    w = graph.edge_weight.astype(np.float64)
    if self_loops:
        d = np.arange(n)
        r = np.concatenate([r, d]); c = np.concatenate([c, d])
        w = np.concatenate([w, np.ones(n)])
    deg = np.bincount(r, weights=w, minlength=n)
    inv = np.zeros_like(deg)
    np.divide(1.0, np.sqrt(deg), out=inv, where=deg > 0)
    vals = inv[r] * w * inv[c]
    idx = torch.from_numpy(np.vstack([r, c]).astype(np.int64))
    return torch.sparse_coo_tensor(idx, torch.from_numpy(vals.astype(np.float32)),
                                   (n, n)).coalesce()


# ------------------------------------------------------------------------ model
class PriorGCN(nn.Module):
    """Graph convolution over a fixed normalised adjacency, with a low-rank head."""

    def __init__(self, in_dim: int, rank: int, *, hidden: int = 128, layers: int = 2,
                 dropout: float = 0.3):
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden)
        self.conv = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(layers))
        self.norm = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.head = nn.Linear(hidden, rank)
        self.dropout = dropout
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.inp(x))
        for lin, ln in zip(self.conv, self.norm):
            m = torch.sparse.mm(adj, h)          # one hop of message passing
            # Residual from the node's own features: without it a shallow GCN still drifts
            # toward the component mean, and the mean is what we are trying to beat.
            h = ln(h + F.gelu(lin(m)))
            h = F.dropout(h, self.dropout, self.training)
        return self.head(h)


@dataclass
class GNNFit:
    """A fitted model plus everything `predict` needs. Nothing here reads dev or final."""
    model: PriorGCN
    adj: torch.Tensor
    x: torch.Tensor
    node_of_target: np.ndarray        # (n_targets,) row in the graph, -1 if absent
    basis: np.ndarray                 # (K, G) orthonormal, from centred train deltas
    mean: np.ndarray                  # (G,) fitted train mean
    cols: np.ndarray                  # (n_targets,) panel column of the target, -1 if off
    dip: float
    history: list
    best_epoch: int
    best_val: float

    @torch.no_grad()
    def coefficients(self, q) -> np.ndarray:
        self.model.eval()
        out = self.model(self.x, self.adj).cpu().numpy()
        node = self.node_of_target[np.asarray(q, dtype=np.int64)]
        c = np.zeros((len(node), self.basis.shape[0]), dtype=np.float32)
        ok = node >= 0
        c[ok] = out[node[ok]]
        return c

    def predict(self, q, *, dip: bool = True) -> np.ndarray:
        """`mean + c @ V`, then the on-target dip written over the target's own column."""
        q = np.asarray(q, dtype=np.int64)
        pred = self.mean[None, :] + self.coefficients(q) @ self.basis
        if dip:
            cols = self.cols[q]
            good = cols >= 0
            pred[np.flatnonzero(good), cols[good]] = self.dip
        return pred.astype(np.float32)


# ---------------------------------------------------------------------- fitting
def centred_residual(Y: np.ndarray, mean: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """`Y - mean` with each row's OWN transcript zeroed.

    The on-target dip is a different quantity from the trans response: it is restored
    analytically at predict time, exactly as `model.py` and `gene_gain` do. Zeroing it here
    keeps one enormous entry per row out of the gradient, and -- because it is zeroed rather
    than masked -- lets the whole loss be computed in coefficient space.
    """
    R = (np.asarray(Y, np.float32) - mean[None, :]).copy()
    good = cols >= 0
    R[np.flatnonzero(good), cols[good]] = 0.0
    return R


def _loss(ch, c_true, beta):
    """MSE plus a cosine term, in coefficient space.

    This is NOT an approximation of the gene-space loss -- it IS the gene-space loss. `V`
    is orthonormal, so for any coefficient vectors `a, b`: `||aV - bV|| = ||a - b||` and
    `cos(aV, bV) = cos(a, b)`. Working in 64 dimensions instead of 8,563 therefore changes
    nothing but the cost, which drops by more than an order of magnitude.
    """
    mse = (ch - c_true).pow(2).mean()
    cos = F.cosine_similarity(ch, c_true, dim=1, eps=1e-8).mean()
    return mse + beta * (1.0 - cos), float(mse), float(cos)


def fit_gnn(rec, graph, splits, *, rank: int = 64, hidden: int = 128, layers: int = 2,
            dropout: float = 0.3, go_dim: int = 256, use_spectral: bool = True,
            use_go: bool = True, use_degree: bool = True,
            features: np.ndarray | None = None,
            adjacency: torch.Tensor | None = None,
            lr: float = 3e-3, weight_decay: float = 1e-4, epochs: int = 600,
            beta: float = 1.0, patience: int = 120, seed: int = 0,
            threads: int | None = None, verbose: bool = False) -> GNNFit:
    """Fit the GCN on `train`, select the stopping epoch on `val`. `dev` is never read.

    Selection is on `val` COSINE of the centred residual, which is the training objective's
    discriminative half; `val` PDS is reported by the caller. Using `dev` to stop would make
    every dev number reported afterwards a training number.
    """
    if threads:
        torch.set_num_threads(int(threads))
    torch.manual_seed(seed)
    np.random.seed(seed)

    tr = np.asarray(splits["train_idx"], dtype=np.int64)
    va = np.asarray(splits["val_idx"], dtype=np.int64)
    Y = np.asarray(rec.delta, dtype=np.float32)
    cols = np.asarray(rec.target_col, dtype=np.int64)
    n_genes = Y.shape[1]

    # --- output basis and fitted mean, from train only. `mean` is Perturbation-Mean
    # itself, unmodified, so the baseline the handbook gates on stays exactly comparable.
    mean = Y[tr].mean(0)
    Rtr = centred_residual(Y[tr], mean, cols[tr])
    k = int(min(rank, min(Rtr.shape) - 1))
    _, _, Vt = np.linalg.svd(Rtr, full_matrices=False)
    V = np.ascontiguousarray(Vt[:k]).astype(np.float32)

    valid = cols[tr] >= 0
    dip = float(np.median(Y[tr][valid, cols[tr][valid]])) if valid.any() else 0.0

    # --- graph tensors
    X = (node_features(graph, go_dim=go_dim, use_spectral=use_spectral, use_go=use_go,
                       use_degree=use_degree, seed=seed)
         if features is None else np.asarray(features, np.float32))
    adj = normalised_adjacency(graph) if adjacency is None else adjacency
    x = torch.from_numpy(X)
    node_of_target = graph.index_of(np.asarray(rec.target_key, dtype=str))

    pieces = {}
    for name, idx in (("train", tr), ("val", va)):
        R = centred_residual(Y[idx], mean, cols[idx])
        pieces[name] = (torch.from_numpy(node_of_target[idx].clip(min=0)),
                        torch.from_numpy(R @ V.T))

    model = PriorGCN(X.shape[1], k, hidden=hidden, layers=layers, dropout=dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best, best_epoch, best_state, history = -np.inf, -1, None, []
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        out = model(x, adj)
        n, c_true = pieces["train"]
        loss, mse, cos = _loss(out[n], c_true, beta)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step(); sched.step()

        model.eval()
        with torch.no_grad():
            out = model(x, adj)
            n, c_true = pieces["val"]
            _, vmse, vcos = _loss(out[n], c_true, beta)
        history.append({"epoch": ep, "train_mse": mse, "train_cos": cos,
                        "val_mse": vmse, "val_cos": vcos})
        if vcos > best:
            best, best_epoch = vcos, ep
            best_state = {k2: v.detach().clone() for k2, v in model.state_dict().items()}
        if verbose and ep % 50 == 0:
            print(f"    ep {ep:>4}  train cos {cos:.4f} mse {mse:.4f}   "
                  f"val cos {vcos:.4f} mse {vmse:.4f}", flush=True)
        if ep - best_epoch > patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return GNNFit(model, adj, x, node_of_target, V, mean, cols, dip,
                  history, best_epoch, float(best))
