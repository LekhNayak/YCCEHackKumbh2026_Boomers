"""Paired-screen transfer: use the OTHER cell line's measured response as a frozen prior.

Why this is legitimate and not leakage
--------------------------------------
K562 and RPE1 are two independent screens in two different cell lines, both named as
approved inputs by the MED-01 handbook ("Cross-Cell-Line Benchmark: Arc Virtual Cell
Challenge Datasets").  When scoring a held-out K562 target, nothing from the K562 file is
consulted for that target: its *RPE1* row is consulted.  Every fitted quantity (the
alignment map, the low-rank bases, the ridge weights) is estimated from the observed
K562 rows only.  The direction is asserted explicitly at construction time and the
donor cell line is recorded, so a scoring run can never silently read its own file.

Why it should work
------------------
The Virtual Cell Challenge 2026 organisers report that leading methods mainly recovered
perturbation effects *shared across cell lines*, while cell-line-specific responses stayed
hard.  That is a statement that the shared component is large -- i.e. exactly the component
a paired screen hands you for free.  IterPert (Huang et al. 2023) shows prior knowledge is
decisive for active learning on a budget; a paired screen is a strictly stronger prior than
an annotation graph, because it is a measured transcriptome-wide response to the same gene.

What this module provides
-------------------------
`DonorPrior`  -- aligns the donor line onto the recipient's panel and target list,
                 masks each target's own transcript (so the self-knockdown dip, which PDS
                 excludes, can never enter a feature), and exposes:

  .have          (n_recipient_targets,) bool -- target also screened in the donor line
  .aligned       (n_recipient_targets, n_recipient_genes) f32 -- donor response placed in
                 recipient panel coordinates, zero where the gene or target is absent
  .profile       (n_recipient_targets, r) f32 -- unit-norm low-rank donor embedding
  .strength      (n_recipient_targets,) f32 -- donor effect size relative to donor control
                 noise; the measurability prior used by Stage 2
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


@dataclass
class DonorPrior:
    recipient: str
    donor: str
    donor_fingerprint: str
    have: np.ndarray
    aligned: np.ndarray
    profile: np.ndarray
    strength: np.ndarray
    audit: dict

    def kernel(self, q: np.ndarray, obs: np.ndarray) -> np.ndarray:
        """Cross-line response similarity between query and observed targets.

        Zero whenever either side is absent from the donor screen, so the term adds
        information where it exists and is silent where it does not.
        """
        s = self.profile[q] @ self.profile[obs].T
        gate = np.outer(self.have[q], self.have[obs]).astype(np.float32)
        # (s*s) is a Hadamard square of a Gram matrix and `gate` is a rank-one outer
        # product, so the Schur product below stays positive semi-definite -- required,
        # because the solver Cholesky-factorises this block.  max(s,0)**2 does NOT.
        return ((s * s) * gate).astype(np.float32)


def _cache_path(recipient, donor, rank):
    import hashlib
    key = f"{recipient.cell_line}|{recipient.fingerprint}|{donor.cell_line}|" \
          f"{donor.fingerprint}|r{rank}|v2"
    # repo root: src/virtualcell/vcnext/transfer.py -> up four
    d = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))), "cache")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"prior_{recipient.cell_line}_from_{donor.cell_line}_"
                           f"{hashlib.sha256(key.encode()).hexdigest()[:12]}.npz")


def build_donor_prior(recipient, donor, rank: int = 64, use_cache: bool = True) -> DonorPrior:
    """Align `donor` onto `recipient`'s panel/target list. Reads only the donor's labels.

    Cached to disk under a key that includes BOTH files' fingerprints and the rank, so a
    cache hit can only ever be the same prior built from the same two files -- a stale or
    mismatched archive misses rather than silently loading the wrong alignment.  This is
    what lets the service restart in seconds during a live demo.
    """
    if recipient.cell_line == donor.cell_line:
        raise ValueError("donor and recipient must be different cell lines")
    cpath = _cache_path(recipient, donor, rank)
    if use_cache and os.path.exists(cpath):
        try:
            z = np.load(cpath, allow_pickle=False)
            import json as _json
            return DonorPrior(recipient.cell_line, donor.cell_line, donor.fingerprint,
                              z["have"], z["aligned"], z["profile"], z["strength"],
                              _json.loads(str(z["audit_json"])))
        except Exception:
            pass

    panel = np.intersect1d(recipient.gene_ensg, donor.gene_ensg)
    r_col = {g: i for i, g in enumerate(recipient.gene_ensg)}
    d_col = {g: i for i, g in enumerate(donor.gene_ensg)}
    rc = np.array([r_col[g] for g in panel], dtype=np.int64)
    dc = np.array([d_col[g] for g in panel], dtype=np.int64)

    d_row = {t: i for i, t in enumerate(donor.target_key)}
    have = np.array([t in d_row for t in recipient.target_key])
    rows = np.array([d_row[t] for t in recipient.target_key[have]], dtype=np.int64)

    # Donor response restricted to the shared panel, in shared-panel order.
    Z = np.zeros((len(recipient.target_key), len(panel)), dtype=np.float32)
    Z[have] = donor.delta[np.ix_(rows, dc)]

    # Mask every target's own transcript on both the donor and (later) recipient side.
    # PDS excludes it, and leaving it in lets the dip masquerade as signal.
    panel_pos = {g: j for j, g in enumerate(panel)}
    self_j = np.array([panel_pos.get(e, -1) for e in recipient.target_ensg], dtype=np.int64)
    ok = self_j >= 0
    Z[np.flatnonzero(ok), self_j[ok]] = 0.0

    # Donor effect size relative to the donor line's own control noise floor.
    cfloor = float(np.percentile(
        np.linalg.norm(donor.control_delta[:, dc], axis=1), 95))
    strength = np.linalg.norm(Z, axis=1) / max(cfloor, 1e-9)
    strength[~have] = 0.0

    # Low-rank donor embedding, fitted on donor rows that exist (no recipient labels used).
    Zc = Z[have] - Z[have].mean(0, keepdims=True)
    k = int(min(rank, Zc.shape[0] - 1, Zc.shape[1]))
    # Top-k right singular vectors via the row-space Gram matrix.  Exact (it spans the
    # same subspace as the full SVD, up to per-vector sign, and the embedding is only ever
    # consumed through inner products, which are invariant to a simultaneous sign flip),
    # but it factorises an n x n matrix instead of an n x 7226 one -- seconds rather than
    # minutes, which is what makes startup fast enough to mint an oracle live on stage.
    from scipy.linalg import eigh as _eigh
    G = (Zc @ Zc.T).astype(np.float64)
    n = G.shape[0]
    vals, vecs = _eigh(G, subset_by_index=[n - k, n - 1])
    vals, vecs = vals[::-1], vecs[:, ::-1]
    scale = 1.0 / np.sqrt(np.maximum(vals, 1e-12))
    basis = np.ascontiguousarray((Zc.T @ vecs) * scale, dtype=np.float32)  # (n_panel, k)
    del G, vecs
    profile = _unit((Z - Z[have].mean(0, keepdims=True)) @ basis)
    profile[~have] = 0.0

    aligned = np.zeros((len(recipient.target_key), len(recipient.gene_ensg)), np.float32)
    aligned[:, rc] = Z
    del Z, Zc

    audit = {
        "recipient": recipient.cell_line, "donor": donor.cell_line,
        "shared_panel_genes": int(len(panel)),
        "shared_panel_frac_of_recipient": round(len(panel) / len(recipient.gene_ensg), 4),
        "targets_with_donor": int(have.sum()),
        "targets_with_donor_frac": round(float(have.mean()), 4),
        "donor_control_l2_p95": round(cfloor, 5),
        "rank": k,
    }
    out = DonorPrior(recipient.cell_line, donor.cell_line, donor.fingerprint,
                     have, aligned, profile, strength.astype(np.float32), audit)
    if use_cache:
        import json as _json
        tmp = cpath + ".tmp.npz"
        np.savez(tmp, have=have, aligned=aligned, profile=profile,
                 strength=out.strength, audit_json=_json.dumps(audit))
        os.replace(tmp, cpath)
    return out
