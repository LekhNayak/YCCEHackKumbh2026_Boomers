"""Frozen gene priors: the STRING interaction graph and GO annotations, as arrays.

The handbook's approved frozen priors are "Gene Ontology (GO) annotations, STRING
protein-protein interaction graphs, Harmonizome similarity matrices, NCBI Gene text
embeddings, or precomputed ESM2". This project has used none of them -- it uses the other
Replogle screen, which is not on that list. This module closes that gap for the first two.

WHAT THIS EMITS, AND WHY IT IS A GRAPH. The intended consumer is a graph neural network, so
the artefact is the EDGE LIST plus NODE FEATURES, not a fixed-width embedding: a GNN learns
its own representation and needs the topology to do it. A spectral embedding of the same
adjacency is emitted alongside, because it costs one extra decomposition and serves as both
optional node features and a linear baseline to measure a GNN against.

Nothing here imports torch. It produces numpy and scipy arrays; the consumer picks the
framework.

IDENTIFIERS. Every join goes through Ensembl gene ids. `docs/DATASET_AUDIT_REPORT.md` §9 is
explicit that symbol joins fail on this data -- perturbation labels carry symbols while
`var_names` carry Ensembl ids -- so STRING's `ENSP -> ENSG` comes from its own aliases file
(`Ensembl_gene` source), and GO's symbols are resolved through STRING's alias table first
and the panel's own symbol/Ensembl pairs second.

GO TRUE-PATH PROPAGATION. A gene annotated to a specific term is implicitly annotated to
every ancestor of that term. Without propagation two genes on sibling terms share no
feature at all, which would make the GO block far sparser and less useful than it is. The
ancestor closure over `is_a` and `part_of` is applied by default and can be switched off.

NOT A SIMILARITY KERNEL. `docs/DATASET_AUDIT_REPORT.md` §8 records that a co-expression
prior used as a fixed 10-nearest-neighbour average scored cosine 0.199 against 0.235 for
simply predicting the global mean. That is a measured argument against UN-LEARNED
propagation, not against graphs. Nothing in this module averages over neighbours; it hands
the topology to a model that learns how to use it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import gzip
import hashlib
import json
import os

import numpy as np
import scipy.sparse as sp

#: Source files, as downloaded into their own directory.
FILES = {
    "links": "9606.protein.links.v12.0.txt.gz",
    "aliases": "9606.protein.aliases.v12.0.txt.gz",
    "gaf": "goa_human.gaf.gz",
    "obo": "go-basic.obo",
}
#: Electronically inferred annotations. Most of GO's coverage, least of its reliability.
IEA = "IEA"
#: GO aspects: biological process, molecular function, cellular component.
ASPECTS = ("P", "F", "C")


@dataclass(frozen=True)
class PriorGraph:
    """A gene graph with node attributes, indexed by Ensembl gene id."""

    nodes: np.ndarray                 # (N,) ENSG, sorted and unique
    edge_index: np.ndarray            # (2, E) int64, undirected (both directions stored)
    edge_weight: np.ndarray           # (E,) float32 in (0, 1]
    go: sp.csr_matrix                 # (N, T) binary gene x GO term
    go_terms: np.ndarray              # (T,) GO ids
    go_aspect: np.ndarray             # (T,) one of P / F / C
    embedding: np.ndarray             # (N, K) spectral embedding of the adjacency
    degree: np.ndarray                # (N,) int32, unweighted
    weighted_degree: np.ndarray       # (N,) float32
    params: dict = field(default_factory=dict)
    audit: dict = field(default_factory=dict)

    def index_of(self, ensg) -> np.ndarray:
        """Row index of each id, -1 where the graph does not carry it."""
        q = np.asarray(ensg, dtype=str)
        pos = np.searchsorted(self.nodes, q)
        pos = np.clip(pos, 0, len(self.nodes) - 1)
        return np.where(self.nodes[pos] == q, pos, -1).astype(np.int64)


# --------------------------------------------------------------------------- STRING
def ensp_to_ensg(aliases_path: str) -> dict:
    """`9606.ENSP...` -> `ENSG...`, from the alias rows STRING tags `Ensembl_gene`."""
    out = {}
    with gzip.open(aliases_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3 or not parts[1].startswith("ENSG"):
                continue
            if "Ensembl_gene" in parts[2]:
                out.setdefault(parts[0], parts[1])
    return out


def symbol_to_ensg(aliases_path: str) -> dict:
    """Uppercased symbol -> ENSG, via STRING's alias table. A fallback bridge for GO."""
    ensg = ensp_to_ensg(aliases_path)
    out = {}
    with gzip.open(aliases_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            gene = ensg.get(parts[0])
            alias = parts[1].strip().upper()
            # Only name-like sources; skip accession namespaces that collide across genes.
            if gene and alias and ("UniProt_GN" in parts[2] or "BLAST_UniProt_GN" in parts[2]
                                   or parts[2] == "Ensembl_EntrezGene"):
                out.setdefault(alias, gene)
    return out


def _stream_pairs(links_path: str, mapping: dict, min_score: int):
    """Yield `(gene_a, gene_b, score)` for mapped, above-threshold, non-self edges."""
    with gzip.open(links_path, "rt", encoding="utf-8", errors="replace") as fh:
        header = fh.readline()
        sep = "\t" if "\t" in header else " "
        for line in fh:
            a, b, s = line.rstrip("\n").split(sep)[:3]
            score = int(s)
            if score < min_score:
                continue
            ga, gb = mapping.get(a), mapping.get(b)
            if ga is None or gb is None or ga == gb:
                continue
            yield ga, gb, score


def string_graph(links_path: str, aliases_path: str, seed_ensg, *, min_score: int = 700,
                 include_neighbours: bool = True):
    """Induced STRING subgraph on `seed_ensg`, optionally plus their 1-hop neighbours.

    Two streaming passes. The first discovers the node universe, the second keeps only the
    edges whose BOTH endpoints are in it, so the result is a proper induced subgraph rather
    than a star around the seed set -- neighbours are connected to each other too, which is
    what gives a GNN paths to propagate along.
    """
    mapping = ensp_to_ensg(aliases_path)
    seed = set(map(str, seed_ensg))
    universe = set(seed)
    if include_neighbours:
        for ga, gb, _ in _stream_pairs(links_path, mapping, min_score):
            if ga in seed:
                universe.add(gb)
            elif gb in seed:
                universe.add(ga)

    nodes = np.array(sorted(universe), dtype=str)
    pos = {g: i for i, g in enumerate(nodes)}
    rows, cols, vals = [], [], []
    for ga, gb, score in _stream_pairs(links_path, mapping, min_score):
        ia, ib = pos.get(ga), pos.get(gb)
        if ia is None or ib is None:
            continue
        rows.append(ia); cols.append(ib); vals.append(score)

    r = np.asarray(rows, dtype=np.int64)
    c = np.asarray(cols, dtype=np.int64)
    w = np.asarray(vals, dtype=np.float32) / 1000.0        # STRING scores are 0..1000
    # STRING lists each undirected pair twice; collapse to canonical (lo, hi) then mirror,
    # so `edge_index` is exactly symmetric and carries no duplicate.
    lo, hi = np.minimum(r, c), np.maximum(r, c)
    key = lo * len(nodes) + hi
    _, first = np.unique(key, return_index=True)
    lo, hi, w = lo[first], hi[first], w[first]
    edge_index = np.vstack([np.concatenate([lo, hi]), np.concatenate([hi, lo])])
    edge_weight = np.concatenate([w, w])
    return nodes, edge_index, edge_weight


# ------------------------------------------------------------------------------ GO
def obo_parents(obo_path: str):
    """`{term: set(direct parents)}` over `is_a` and `part_of`, plus `{term: namespace}`."""
    parents, namespace, cur, ns, obsolete = {}, {}, None, None, False
    NS = {"biological_process": "P", "molecular_function": "F", "cellular_component": "C"}
    with open(obo_path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line == "[Term]":
                cur, ns, obsolete = None, None, False
                continue
            if line.startswith("["):                        # [Typedef] and friends
                cur = None
                continue
            if cur is None and line.startswith("id: GO:"):
                cur = line[4:].strip()
                parents.setdefault(cur, set())
                continue
            if cur is None:
                continue
            if line.startswith("namespace: "):
                ns = NS.get(line[11:].strip())
                namespace[cur] = ns
            elif line.startswith("is_obsolete: true"):
                obsolete = True
                parents.pop(cur, None)
                namespace.pop(cur, None)
                cur = None
            elif line.startswith("is_a: GO:"):
                parents[cur].add(line[6:].split("!")[0].strip())
            elif line.startswith("relationship: part_of GO:"):
                parents[cur].add(line[22:].split("!")[0].strip())
    return parents, namespace


def ancestors(term: str, parents: dict, memo: dict) -> set:
    """Transitive closure of `term`'s parents, memoised. Cycles cannot occur in a DAG."""
    if term in memo:
        return memo[term]
    memo[term] = set()                                      # guards a malformed cycle
    out = set()
    for p in parents.get(term, ()):
        out.add(p)
        out |= ancestors(p, parents, memo)
    memo[term] = out
    return out


def parse_gaf(gaf_path: str, resolve, *, exclude_iea: bool = False):
    """`(ensg, go_id, aspect)` triples from a GAF, dropping `NOT`-qualified annotations."""
    seen, unresolved = set(), set()
    with gzip.open(gaf_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("!"):
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 9:
                continue
            symbol, qualifier, go_id, evidence, aspect = f[2], f[3], f[4], f[6], f[8]
            if "NOT" in qualifier:                          # an explicit negative annotation
                continue
            if exclude_iea and evidence == IEA:
                continue
            if aspect not in ASPECTS:
                continue
            gene = resolve(symbol)
            if gene is None:
                unresolved.add(symbol)
                continue
            seen.add((gene, go_id, aspect))
    return seen, unresolved


def go_matrix(triples, nodes, parents, namespace, *, propagate: bool = True,
              min_term: int = 5, max_term: int = 500):
    """Sparse binary gene x term matrix over `nodes`, with the true-path closure applied."""
    pos = {g: i for i, g in enumerate(nodes)}
    memo: dict = {}
    per_gene: dict = {}
    for gene, go_id, _ in triples:
        i = pos.get(gene)
        if i is None:
            continue
        bag = per_gene.setdefault(i, set())
        bag.add(go_id)
        if propagate:
            bag |= ancestors(go_id, parents, memo)

    counts: dict = {}
    for bag in per_gene.values():
        for t in bag:
            counts[t] = counts.get(t, 0) + 1
    keep = sorted(t for t, n in counts.items() if min_term <= n <= max_term)
    tpos = {t: j for j, t in enumerate(keep)}

    rows, cols = [], []
    for i, bag in per_gene.items():
        for t in bag:
            j = tpos.get(t)
            if j is not None:
                rows.append(i); cols.append(j)
    M = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                      shape=(len(nodes), len(keep)))
    terms = np.array(keep, dtype=str)
    aspect = np.array([namespace.get(t, "?") for t in keep], dtype=str)
    return M, terms, aspect, counts


# ----------------------------------------------------------------------- embedding
def spectral_embedding(edge_index, edge_weight, n_nodes, k: int = 64):
    """Top-k singular vectors of the symmetrically normalised adjacency."""
    A = sp.coo_matrix((edge_weight, (edge_index[0], edge_index[1])),
                      shape=(n_nodes, n_nodes)).tocsr()
    d = np.asarray(A.sum(1)).ravel()
    inv = np.zeros_like(d)
    np.divide(1.0, np.sqrt(d), out=inv, where=d > 0)
    D = sp.diags(inv)
    N = D @ A @ D
    k = int(min(k, max(1, min(N.shape) - 2)))
    from scipy.sparse.linalg import svds
    u, s, _ = svds(N.astype(np.float64), k=k)
    order = np.argsort(-s)
    return (u[:, order] * s[order]).astype(np.float32)


# --------------------------------------------------------------------------- build
def _cache_path(root: str, params: dict, src: dict) -> str:
    """Keyed on every parameter AND the digest of each source file.

    Same contract as `transfer.py::_cache_path`: a stale download or a changed parameter
    MISSES rather than silently returning the wrong graph.
    """
    h = hashlib.sha256()
    h.update(json.dumps(params, sort_keys=True).encode())
    for name in sorted(src):
        st = os.stat(src[name])
        with open(src[name], "rb") as fh:
            head = fh.read(1 << 20)
        h.update(f"{name}|{st.st_size}|".encode())
        h.update(hashlib.sha256(head).digest())
    d = os.path.join(root, "cache")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"priors_{h.hexdigest()[:16]}.npz")


def build_prior_graph(seed_ensg, priors_dir: str, cache_root: str, *, min_score: int = 700,
                      include_neighbours: bool = True, exclude_iea: bool = False,
                      propagate: bool = True, min_term: int = 5, max_term: int = 500,
                      embedding_dim: int = 64, use_cache: bool = True,
                      panel_symbols=None) -> PriorGraph:
    """Build (or load) the STRING graph with GO node attributes over `seed_ensg`."""
    src = {k: os.path.join(priors_dir, v) for k, v in FILES.items()}
    missing = [p for p in src.values() if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"missing prior sources: {missing}")

    params = {"min_score": min_score, "include_neighbours": include_neighbours,
              "exclude_iea": exclude_iea, "propagate": propagate, "min_term": min_term,
              "max_term": max_term, "embedding_dim": embedding_dim,
              "n_seed": int(len(seed_ensg)),
              "seed_sha": hashlib.sha256("\n".join(map(str, sorted(set(map(str, seed_ensg)))))
                                         .encode()).hexdigest()[:16]}
    cpath = _cache_path(cache_root, params, src)
    if use_cache and os.path.exists(cpath):
        z = np.load(cpath, allow_pickle=False)
        go = sp.csr_matrix((z["go_data"], z["go_indices"], z["go_indptr"]),
                           shape=tuple(z["go_shape"]))
        return PriorGraph(z["nodes"].astype(str), z["edge_index"], z["edge_weight"], go,
                          z["go_terms"].astype(str), z["go_aspect"].astype(str),
                          z["embedding"], z["degree"], z["weighted_degree"],
                          json.loads(str(z["params_json"])), json.loads(str(z["audit_json"])))

    nodes, edge_index, edge_weight = string_graph(
        src["links"], src["aliases"], seed_ensg,
        min_score=min_score, include_neighbours=include_neighbours)

    bridge = symbol_to_ensg(src["aliases"])
    panel = {str(s).upper(): str(g) for s, g in (panel_symbols or [])}

    def resolve(symbol):
        u = symbol.strip().upper()
        return panel.get(u) or bridge.get(u)

    triples, unresolved = parse_gaf(src["gaf"], resolve, exclude_iea=exclude_iea)
    parents, namespace = obo_parents(src["obo"])
    go, go_terms, go_aspect, counts = go_matrix(
        triples, nodes, parents, namespace,
        propagate=propagate, min_term=min_term, max_term=max_term)

    A = sp.coo_matrix((edge_weight, (edge_index[0], edge_index[1])),
                      shape=(len(nodes), len(nodes))).tocsr()
    degree = np.asarray((A > 0).sum(1)).ravel().astype(np.int32)
    weighted_degree = np.asarray(A.sum(1)).ravel().astype(np.float32)
    embedding = spectral_embedding(edge_index, edge_weight, len(nodes), embedding_dim)

    audit = {
        "n_nodes": int(len(nodes)),
        "n_edges_undirected": int(edge_index.shape[1] // 2),
        "n_go_annotations": int(go.nnz),
        "n_go_terms_kept": int(go.shape[1]),
        "n_go_terms_seen": int(len(counts)),
        "n_symbols_unresolved": int(len(unresolved)),
        "isolated_nodes": int((degree == 0).sum()),
        "genes_without_go": int((np.asarray(go.sum(1)).ravel() == 0).sum()),
    }
    g = PriorGraph(nodes, edge_index, edge_weight, go, go_terms, go_aspect, embedding,
                   degree, weighted_degree, params, audit)
    if use_cache:
        np.savez_compressed(
            cpath, nodes=nodes, edge_index=edge_index, edge_weight=edge_weight,
            go_data=go.data, go_indices=go.indices, go_indptr=go.indptr,
            go_shape=np.asarray(go.shape), go_terms=go_terms, go_aspect=go_aspect,
            embedding=embedding, degree=degree, weighted_degree=weighted_degree,
            params_json=json.dumps(params), audit_json=json.dumps(audit))
    return g
