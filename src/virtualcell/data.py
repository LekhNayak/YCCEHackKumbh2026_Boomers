"""Loading and auditing of the Replogle et al. (2022) normalized pseudobulk H5AD files.

Read with h5py rather than anndata so the module works in a bare environment and
never materializes more than one dense copy of the matrix.

What .X actually contains (established empirically in docs/DATASET_AUDIT_REPORT.md,
not inferred from the variable name): one row per CRISPRi perturbation (pseudobulk,
NOT per cell) and one column per measured gene, holding a z-normalized relative
expression shift against the non-targeting controls.  It is already a delta.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field

import h5py
import numpy as np

CONTROL_LABEL = "non-targeting"


def _decode(arr) -> np.ndarray:
    return np.array([b.decode() if isinstance(b, bytes) else str(b) for b in arr])


def is_valid_ensembl(gene_id: str) -> bool:
    """RPE1 carries the literal string 'nan' where an Ensembl id is missing."""
    return isinstance(gene_id, str) and gene_id.startswith("ENSG")


def grouping_key(symbol: str, ensembl_id: str) -> str:
    """Replicate-collapsing key: the Ensembl id, or the symbol when the id is missing.

    Grouping purely on the Ensembl id merges every target whose id is absent into one
    pseudo-target. In RPE1 the literal 'nan' is shared by RBM14-RBM4, PRSS50 and
    NEDD8-MDP1 -- three distinct read-through/fusion perturbations collapsed into a single
    row. Falling back to the symbol keeps them apart (2,391 -> 2,393 targets).
    """
    return ensembl_id if is_valid_ensembl(ensembl_id) else f"SYMBOL:{symbol}"


def parse_obs_name(name: str) -> tuple[str, str, str]:
    """`{library_id}_{SYMBOL}_{P1|P2|P1P2}_{ENSG}` -> (symbol, protospacer, ensembl_id).

    Non-targeting controls carry the literal 'non-targeting' in all three slots.
    """
    parts = name.split("_")
    if len(parts) < 4:
        raise ValueError(f"unexpected obs name layout: {name!r}")
    return parts[1], parts[-2], parts[-1]


def file_fingerprint(path: str, nbytes: int = 1 << 20) -> str:
    """Cheap reproducible dataset fingerprint: size + sha256 of head and tail."""
    size = os.path.getsize(path)
    h = hashlib.sha256(str(size).encode())
    with open(path, "rb") as fh:
        h.update(fh.read(nbytes))
        if size > 2 * nbytes:
            fh.seek(-nbytes, os.SEEK_END)
            h.update(fh.read(nbytes))
    return f"{size}:{h.hexdigest()[:16]}"


@dataclass
class PerturbationData:
    """One cell line, cleaned and collapsed to one row per target gene."""

    cell_line: str
    path: str
    fingerprint: str
    delta: np.ndarray            # (n_targets, n_genes) float32, mean over replicates
    target_ensg: np.ndarray      # (n_targets,) perturbed gene Ensembl id ('nan' if absent)
    target_symbol: np.ndarray    # (n_targets,) perturbed gene symbol
    target_key: np.ndarray       # (n_targets,) UNIQUE id -- use this for splits
    n_replicates: np.ndarray     # (n_targets,) rows averaged into each target
    control_delta: np.ndarray    # (n_controls, n_genes) non-targeting rows
    gene_ensg: np.ndarray        # (n_genes,) measured gene Ensembl ids
    gene_symbol: np.ndarray      # (n_genes,) measured gene symbols
    gene_stats: dict[str, np.ndarray] = field(default_factory=dict)  # var/* columns
    dropped_genes: np.ndarray = field(default_factory=lambda: np.array([], dtype=object))
    audit: dict = field(default_factory=dict)

    @property
    def target_col(self) -> np.ndarray:
        """Column index of each target's own transcript, or -1 when not measured.

        Looks up the Ensembl id first and falls back to the gene symbol, so a target whose
        id is missing can still be located if its symbol is on the panel.
        """
        by_id = {e: i for i, e in enumerate(self.gene_ensg)}
        by_sym = {s: i for i, s in enumerate(self.gene_symbol)}
        return np.array([by_id.get(e, by_sym.get(s, -1))
                         for e, s in zip(self.target_ensg, self.target_symbol)],
                        dtype=np.int64)


def load_perturbation_data(path: str, cell_line: str | None = None,
                           drop_nonfinite_genes: bool = True, *, fixed_panel: bool = False) -> PerturbationData:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"H5AD not found: {path}\nRun notebooks/00_environment_and_download_v1.ipynb "
            "or attach the Kaggle dataset holding the two Replogle files."
        )
    if cell_line is None:
        cell_line = "K562" if "K562" in os.path.basename(path) else "RPE1"

    with h5py.File(path, "r") as f:
        obs_names = _decode(f["obs"][f["obs"].attrs["_index"]][:])
        gene_ensg = _decode(f["var"][f["var"].attrs["_index"]][:])
        cats = _decode(f["var/__categories/gene_name"][:])
        gene_symbol = cats[f["var/gene_name"][:]]
        X = f["X"].astype(np.float32)[:]
        core_control = f["obs/core_control"][:]
        gene_stats = {k: f["var/" + k][:] for k in
                      ("mean", "std", "cv", "gini", "clean_mean", "clean_std", "clean_cv")}

    parsed = [parse_obs_name(n) for n in obs_names]
    symbol = np.array([p[0] for p in parsed])
    ensg = np.array([p[2] for p in parsed])
    is_control = symbol == CONTROL_LABEL

    audit = {
        "n_obs": int(X.shape[0]),
        "n_genes_raw": int(X.shape[1]),
        "n_control_rows": int(is_control.sum()),
        "n_core_control_rows": int(core_control.sum()),
        "core_control_matches_name": bool((is_control == core_control).all()),
        "nonfinite_cells": int((~np.isfinite(X)).sum()),
        "duplicate_obs_names": int(len(obs_names) - len(set(obs_names))),
        "duplicate_gene_ids": int(len(gene_ensg) - len(set(gene_ensg))),
        "duplicate_gene_symbols": int(len(gene_symbol) - len(set(gene_symbol))),
    }

    # Infinities appear in RPE1 only, confined to a couple of near-zero-baseline
    # stress-response genes; dropping those columns beats imputing a fold change.
    dropped = np.array([], dtype=object)
    if drop_nonfinite_genes:
        # During replay use a versioned panel from the original dataset audit.
        # An unseen label cannot change the feature set or the output dimension.
        if fixed_panel:
            bad_col = np.isin(gene_symbol, ["ATF3", "CCL2"] if cell_line == "RPE1" else [])
        else:
            bad_col = (~np.isfinite(X)).any(axis=0)
        if bad_col.any():
            dropped = gene_symbol[bad_col].copy()
            keep = ~bad_col
            X, gene_ensg, gene_symbol = X[:, keep], gene_ensg[keep], gene_symbol[keep]
            gene_stats = {k: v[keep] for k, v in gene_stats.items()}
    if fixed_panel and not np.isfinite(X).all():
        raise ValueError("Unexpected nonfinite value on the locked replay panel")
    X = np.nan_to_num(X, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    audit["dropped_genes"] = dropped.tolist()
    audit["n_genes"] = int(X.shape[1])

    control_delta = X[is_control]
    P, p_ensg, p_sym = X[~is_control], ensg[~is_control], symbol[~is_control]

    del X
    # Replicates (P1 / P2 / P1P2 of the same gene) must never straddle a split, so
    # collapse them here and let the target gene be the unit of analysis throughout.
    # The key falls back to the symbol when the Ensembl id is missing -- see grouping_key.
    p_key = np.array([grouping_key(s, e) for s, e in zip(p_sym, p_ensg)])
    order = np.argsort(p_key, kind="stable")
    uniq_key, start = np.unique(p_key[order], return_index=True)
    groups = np.split(order, start[1:])
    delta = np.stack([P[g].mean(axis=0) for g in groups]).astype(np.float32)
    n_rep = np.array([len(g) for g in groups], dtype=np.int64)
    t_sym = np.array([p_sym[g[0]] for g in groups])
    uniq = np.array([p_ensg[g[0]] for g in groups])      # may be 'nan' where id was absent

    n_missing_id = int(sum(1 for g in groups if not is_valid_ensembl(p_ensg[g[0]])))
    audit.update(
        n_perturbation_rows=int(len(p_ensg)),
        n_unique_targets=int(len(uniq_key)),
        n_unique_targets_by_ensembl_only=int(len(set(p_ensg))),
        n_targets_with_missing_ensembl=n_missing_id,
        replicate_histogram={int(k): int(v) for k, v in
                             zip(*np.unique(n_rep, return_counts=True))},
    )
    data = PerturbationData(
        cell_line=cell_line, path=path, fingerprint=file_fingerprint(path),
        delta=delta, target_ensg=uniq, target_symbol=t_sym,
        target_key=uniq_key, n_replicates=n_rep,
        control_delta=control_delta, gene_ensg=gene_ensg, gene_symbol=gene_symbol,
        gene_stats=gene_stats, dropped_genes=dropped, audit=audit,
    )
    assert len(set(data.target_key)) == len(data.target_key), "target_key must be unique"
    tc = data.target_col
    audit["n_targets_measured"] = int((tc >= 0).sum())
    if not fixed_panel:
        audit["self_knockdown_median"] = float(
            np.median([delta[i, j] for i, j in enumerate(tc) if j >= 0]))
    return data


def gene_overlap(a: PerturbationData, b: PerturbationData) -> dict:
    ga, gb = set(a.gene_ensg), set(b.gene_ensg)
    ta, tb = set(a.target_ensg), set(b.target_ensg)
    return {
        "genes_a": len(ga), "genes_b": len(gb), "genes_shared": len(ga & gb),
        "targets_a": len(ta), "targets_b": len(tb), "targets_shared": len(ta & tb),
    }
