"""The Ahlmann-Eltze bilinear predictor, and a paired-screen basis for it.

Ahlmann-Eltze, Huber & Anders (*Nature Methods* 22(8):1657-1661, 2025; preprint
10.1101/2024.09.16.613342) show that deep perturbation models do not beat a simple linear
baseline, and the baseline they propose is not a mean -- it is a rank-K BILINEAR map:

    Yhat = b + P W G^T

    b   per-gene mean over the TRAINING perturbations        (this project's `geo.mean`)
    G   (n_genes, K) orthonormal gene basis, the top-K PCs of the centred training matrix
    P   (n_perts, K) perturbation embedding, where the row for a perturbation of gene j is
        **row j of G itself**
    W   (K, K) dense, by ridge normal equations

THE IDEA WORTH HAVING is where `P` comes from. A mean baseline cannot distinguish one unseen
gene from another, so the usual move is an external annotation or a language model. This
needs neither: gene j's behaviour as a READOUT is observed across every training
perturbation, so its row in the gene-PC basis is known even when j itself was never
perturbed. The model then maps "how gene j responds to other perturbations" to "what happens
when you perturb gene j". The only external requirement is that the target be in the measured
panel -- the same transductive constraint this project already carries.

WHY BUILD IT HERE, given this project's kernel model already beats Ridge-Linear by ~0.11
PDS-L1. Not because it is expected to win outright. Because it is a STRUCTURALLY DIFFERENT
estimator, and specifically one that is not a weighted average of observed training
responses. The kernel predictor is a smoother: its output is a convex-ish combination of rows
it has seen, which is exactly why it is under-dispersed (dispersion ratio 1.65 against a
truth of 3.69 before any gain, per-gene sd ratio ~2.6). Post-hoc rescaling of a smoother is
gate-limited -- `scripts/15`, `19` and `21` map that ceiling. A parametric bilinear map has no
such built-in shrinkage toward the training rows, so its dispersion is an empirical question
rather than a structural guarantee. That is the hypothesis this module exists to test.

THE PAIRED-SCREEN VARIANT is theirs, not ours: their best reported configuration takes the
embedding from the PCA of *the other Replogle dataset*. That is the same prior this project
uses, entering through the BASIS rather than as an additive anchor -- so `basis="donor"` is a
faithful reproduction of their best variant, and `basis="both"` is the natural combination.
Note this is a third distinct way to use a paired screen, after Luan et al.'s transfer source
and IterPert's similarity kernel; the prior art discussion in `docs/METHOD.md` covers it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import eigh


def _top_right_singular(R: np.ndarray, k: int) -> np.ndarray:
    """Top-k right singular vectors of R (n_rows, n_cols), via the row Gram matrix.

    Exact up to per-vector sign, and factorises (n_rows, n_rows) instead of
    (n_cols, n_cols) -- 926x926 rather than 8563x8563 here. Sign is irrelevant: the basis is
    only consumed through `P W G^T`, and W absorbs any flip.
    """
    R = np.asarray(R, dtype=np.float64)
    k = int(min(k, R.shape[0] - 1, R.shape[1]))
    if k < 1:
        return np.zeros((R.shape[1], 0), dtype=np.float32)
    Gram = R @ R.T
    n = Gram.shape[0]
    vals, vecs = eigh(Gram, subset_by_index=[n - k, n - 1])
    vals, vecs = vals[::-1], vecs[:, ::-1]
    keep = vals > 1e-10 * max(float(vals[0]), 1e-30)
    vals, vecs = vals[keep], vecs[:, keep]
    V = (R.T @ vecs) / np.sqrt(np.maximum(vals, 1e-12))
    return np.ascontiguousarray(V, dtype=np.float32)       # (n_cols, k), orthonormal columns


@dataclass
class BilinearModel:
    """Fitted `Yhat = b + P W G^T`, with the on-target dip written back afterwards."""

    mean: np.ndarray                 # (n_genes,)
    basis: np.ndarray                # G, (n_genes, K)
    W: np.ndarray                    # (K, K)
    target_col: np.ndarray           # (n_targets,) readout column of each target, -1 if none
    dip: float
    audit: dict = field(default_factory=dict)

    @property
    def rank(self) -> int:
        return int(self.basis.shape[1])

    def embed(self, q: np.ndarray) -> np.ndarray:
        """P for targets `q`: the perturbed gene's own row of G. Zero when it has none."""
        q = np.asarray(q, dtype=np.int64)
        P = np.zeros((len(q), self.basis.shape[1]), dtype=np.float32)
        col = self.target_col[q]
        ok = col >= 0
        P[ok] = self.basis[col[ok]]
        return P

    def predict(self, q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, dtype=np.int64)
        out = self.mean + (self.embed(q) @ self.W) @ self.basis.T
        col = self.target_col[q]
        ok = col >= 0
        out[np.flatnonzero(ok), col[ok]] = self.dip
        return out.astype(np.float32)

    def coverage(self, q: np.ndarray) -> np.ndarray:
        """Per-target embedding norm: 0 means the model falls back to the mean exactly."""
        return np.linalg.norm(self.embed(q), axis=1)


def _masked_residual(Y, rows, mean, target_col):
    """Centred training matrix with each row's own transcript zeroed.

    The knockdown dip is a large, near-constant value sitting in a different column per row.
    Left in, it dominates the leading PCs with something that is the experiment's premise
    rather than a response, so it is masked here exactly as `transfer.build_donor_prior`
    masks it on the donor side.
    """
    R = (Y[rows] - mean).astype(np.float64)
    col = target_col[rows]
    ok = col >= 0
    R[np.flatnonzero(ok), col[ok]] = 0.0
    return R


def fit_bilinear(rec, train_idx, *, rank: int = 64, ridge: float = 0.1,
                 basis: str = "own", prior=None) -> BilinearModel:
    """Fit on `train_idx` only. `basis` is one of own | donor | both.

    `ridge` is their lambda = 0.1, kept as the default so the reproduction is honest; it is a
    numerical-stability term on a K x K system, not a tuned capacity knob.
    """
    train_idx = np.asarray(train_idx, dtype=np.int64)
    Y, tcol = rec.delta, rec.target_col
    mean = Y[train_idx].mean(0)
    R = _masked_residual(Y, train_idx, mean, tcol)

    parts, names = [], []
    if basis in ("own", "both"):
        parts.append(_top_right_singular(R, rank)); names.append("own")
    if basis in ("donor", "both"):
        if prior is None:
            raise ValueError("basis=%r needs a donor prior" % basis)
        # `prior.aligned` is the donor response already scattered onto the RECIPIENT gene
        # index, own transcript masked, zero outside the shared panel -- so its right
        # singular vectors are a basis over this line's genes with no further alignment.
        A = prior.aligned[prior.have].astype(np.float64)
        parts.append(_top_right_singular(A - A.mean(0, keepdims=True), rank))
        names.append("donor")
    if not parts:
        raise ValueError(f"unknown basis {basis!r}")

    G = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=1)
    if len(parts) > 1:
        # Re-orthonormalise: the two bases overlap, and the W solve below assumes G^T G = I.
        G, _ = np.linalg.qr(G.astype(np.float64))
        G = np.ascontiguousarray(G, dtype=np.float32)

    P = np.zeros((len(train_idx), G.shape[1]), dtype=np.float64)
    col = tcol[train_idx]
    ok = col >= 0
    P[ok] = G[col[ok]]

    # argmin_W ||R - P W G^T||_F^2 + ridge*||W||_F^2, with G^T G = I:
    #     W = (P^T P + ridge I)^-1 P^T R G
    K = G.shape[1]
    A = P.T @ P + ridge * np.eye(K)
    W = np.linalg.solve(A, P.T @ (R @ G.astype(np.float64)))

    valid = ok
    dip = float(np.median(Y[train_idx[valid], col[valid]])) if valid.any() else 0.0
    audit = {"basis": basis, "basis_parts": names, "rank": int(K), "ridge": float(ridge),
             "n_train": int(len(train_idx)),
             "train_targets_with_embedding": int(ok.sum()),
             "genes_with_embedding": int((np.abs(G) > 0).any(1).sum()),
             "n_genes": int(G.shape[0])}
    return BilinearModel(mean.astype(np.float32), G, W.astype(np.float32),
                         tcol, dip, audit)
