"""Build the GO + STRING prior graph and audit whether it can carry a GNN.

This script fits no model and reports no score. It answers one question with numbers
before any training time is spent: IS THERE ENOUGH STRUCTURE HERE?

A graph neural network can only help a target that (a) has a node in the graph and
(b) has at least one edge to send messages along. Everything below measures that, plus the
two things that cap how far messages travel -- component fragmentation and degree skew --
and how much node signal GO actually supplies.

The sharpest number is the off-panel reach. 189 of K562's 2057 targets are not readout
columns (`target_col < 0`), so every model in this project that indexes by panel position
predicts them as the mean and can do nothing else. If STRING reaches them, the graph gives
those targets a representation for the first time. That is the clearest argument for the
whole approach, and it is reported per line.

Both cell lines share ONE graph: the node universe is the union of both screens' targets
and panel genes plus the 1-hop STRING ring. One parse, one cache, audited per line.

GO and STRING are frozen external annotations and contain no Replogle measurement, so
nothing here can leak; no split is read and no fit is performed.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from vcnext import compat                                              # noqa: E402
from vcnext import priors                                              # noqa: E402

PRIORS_DIR = os.path.join(HERE, "..", "data", "priors")
CACHE_ROOT = os.path.join(HERE, "..")
OUT = os.path.join(HERE, "..", "outputs", "prior_features_audit.json")
LINES = ("K562", "RPE1")
MIN_SCORE = 700          # STRING's own "high confidence" cut
EMB_DIM = 64


def pct(a, b):
    return 0.0 if b == 0 else round(100.0 * a / b, 2)


def quantiles(x, qs=(0, 25, 50, 75, 90, 99, 100)):
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return {}
    return {f"p{q}": round(float(np.percentile(x, q)), 4) for q in qs}


def main():
    t0 = time.time()
    recs = {line: compat.load(line) for line in LINES}

    # ---- node universe: both screens' targets and panel genes, plus the 1-hop ring
    seed = set()
    sym_pairs = []
    for rec in recs.values():
        seed |= set(map(str, rec.target_key))
        seed |= set(map(str, rec.gene_ensg))
        sym_pairs += list(zip(map(str, rec.gene_symbol), map(str, rec.gene_ensg)))
        sym_pairs += list(zip(map(str, rec.target_symbol), map(str, rec.target_key)))
    print(f"[seed] {len(seed)} Ensembl ids from {len(LINES)} screens "
          f"({len(sym_pairs)} symbol pairs)", flush=True)

    g = priors.build_prior_graph(
        sorted(seed), PRIORS_DIR, CACHE_ROOT, min_score=MIN_SCORE,
        include_neighbours=True, exclude_iea=False, propagate=True,
        min_term=5, max_term=500, embedding_dim=EMB_DIM, panel_symbols=sym_pairs)
    print(f"[graph] {g.audit} in {time.time() - t0:.1f}s", flush=True)

    N = len(g.nodes)
    E = g.edge_index.shape[1]

    # ---- sanity assertions: these are the invariants a GNN consumer will assume
    assert len(set(g.nodes.tolist())) == N, "node ids are not unique"
    assert np.all(g.nodes[:-1] < g.nodes[1:]), "node ids are not sorted"
    assert g.edge_index.min() >= 0 and g.edge_index.max() < N, "edge_index out of bounds"
    assert not np.any(g.edge_index[0] == g.edge_index[1]), "self-loop present"
    fwd = set(zip(g.edge_index[0].tolist(), g.edge_index[1].tolist()))
    assert len(fwd) == E, "duplicate edge present"
    rev = set(zip(g.edge_index[1].tolist(), g.edge_index[0].tolist()))
    assert fwd == rev, "edge_index is not symmetric"
    assert g.edge_weight.min() > 0 and g.edge_weight.max() <= 1.0, "weights out of (0, 1]"
    assert g.embedding.shape == (N, EMB_DIM), "embedding shape"
    assert np.isfinite(g.embedding).all(), "embedding has non-finite entries"
    print("[sanity] 9/9 structural invariants hold", flush=True)

    # ---- connectivity: how far a message can actually travel
    A = sp.coo_matrix((g.edge_weight, (g.edge_index[0], g.edge_index[1])),
                      shape=(N, N)).tocsr()
    n_comp, labels = connected_components(A, directed=False)
    sizes = np.bincount(labels)
    order = np.argsort(-sizes)
    go_per_gene = np.asarray(g.go.sum(1)).ravel()

    audit = {
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "params": g.params,
        "sources": {k: os.path.basename(v) for k, v in priors.FILES.items()},
        "graph": dict(g.audit, **{
            "n_components": int(n_comp),
            "largest_component": int(sizes[order[0]]),
            "largest_component_pct": pct(int(sizes[order[0]]), N),
            "component_sizes_top10": [int(s) for s in sizes[order[:10]]],
            "singleton_components": int((sizes == 1).sum()),
            "degree": quantiles(g.degree),
            "degree_mean": round(float(g.degree.mean()), 3),
            "weighted_degree": quantiles(g.weighted_degree),
            "go_terms_per_gene": quantiles(go_per_gene),
            "go_term_sizes": quantiles(np.asarray(g.go.sum(0)).ravel()),
            "go_terms_by_aspect": {a: int((g.go_aspect == a).sum())
                                   for a in priors.ASPECTS},
            "go_annotations_by_aspect": {
                a: int(g.go[:, g.go_aspect == a].nnz) for a in priors.ASPECTS},
            "embedding_dim": int(g.embedding.shape[1]),
        }),
        "lines": {},
    }

    # ---- per-line coverage, and the off-panel reach that motivates the approach
    for line, rec in recs.items():
        keys = np.asarray(rec.target_key, dtype=str)
        idx = g.index_of(keys)
        in_graph = idx >= 0
        has_edge = np.zeros(len(keys), bool)
        has_edge[in_graph] = g.degree[idx[in_graph]] > 0
        has_go = np.zeros(len(keys), bool)
        has_go[in_graph] = go_per_gene[idx[in_graph]] > 0
        off = np.asarray(rec.target_col) < 0

        panel = g.index_of(np.asarray(rec.gene_ensg, dtype=str))
        n_t = len(keys)
        audit["lines"][line] = {
            "n_targets": int(n_t),
            "n_panel_genes": int(len(rec.gene_ensg)),
            "targets_in_graph": int(in_graph.sum()),
            "targets_in_graph_pct": pct(int(in_graph.sum()), n_t),
            "targets_with_edge": int(has_edge.sum()),
            "targets_with_edge_pct": pct(int(has_edge.sum()), n_t),
            "targets_with_go": int(has_go.sum()),
            "targets_with_go_pct": pct(int(has_go.sum()), n_t),
            "targets_with_both": int((has_edge & has_go).sum()),
            "targets_with_both_pct": pct(int((has_edge & has_go).sum()), n_t),
            "targets_with_neither": int((~has_edge & ~has_go).sum()),
            "targets_isolated_in_graph": int((in_graph & ~has_edge).sum()),
            "panel_genes_in_graph": int((panel >= 0).sum()),
            "panel_genes_in_graph_pct": pct(int((panel >= 0).sum()), len(panel)),
            "off_panel_targets": int(off.sum()),
            "off_panel_reached_by_edge": int((off & has_edge).sum()),
            "off_panel_reached_pct": pct(int((off & has_edge).sum()), int(off.sum())),
            "off_panel_with_go": int((off & has_go).sum()),
            "target_degree": quantiles(g.degree[idx[in_graph]]),
            "target_go_terms": quantiles(go_per_gene[idx[in_graph]]),
        }

    # ---- what IEA evidence is worth, measured on the same node set rather than assumed
    bridge = priors.symbol_to_ensg(os.path.join(PRIORS_DIR, priors.FILES["aliases"]))
    panel_map = {str(s).upper(): str(e) for s, e in sym_pairs}
    resolve = lambda s: panel_map.get(s.strip().upper()) or bridge.get(s.strip().upper())
    parents, namespace = priors.obo_parents(os.path.join(PRIORS_DIR, priors.FILES["obo"]))
    evidence = {}
    for label, drop in (("with_iea", False), ("without_iea", True)):
        tri, unres = priors.parse_gaf(os.path.join(PRIORS_DIR, priors.FILES["gaf"]),
                                      resolve, exclude_iea=drop)
        for prop in (True, False):
            M, terms, _, _ = priors.go_matrix(tri, g.nodes, parents, namespace,
                                              propagate=prop, min_term=5, max_term=500)
            per = np.asarray(M.sum(1)).ravel()
            evidence[f"{label}_{'propagated' if prop else 'direct'}"] = {
                "annotations": int(M.nnz), "terms": int(M.shape[1]),
                "genes_annotated": int((per > 0).sum()),
                "median_terms_per_gene": round(float(np.median(per)), 2),
                "unresolved_symbols": int(len(unres)),
            }
    audit["go_evidence"] = evidence

    # ---- cache round-trip: identical on reload, and a changed parameter must MISS
    g2 = priors.build_prior_graph(
        sorted(seed), PRIORS_DIR, CACHE_ROOT, min_score=MIN_SCORE,
        include_neighbours=True, exclude_iea=False, propagate=True,
        min_term=5, max_term=500, embedding_dim=EMB_DIM, panel_symbols=sym_pairs)
    same = (np.array_equal(g.nodes, g2.nodes)
            and np.array_equal(g.edge_index, g2.edge_index)
            and np.allclose(g.edge_weight, g2.edge_weight)
            and np.array_equal(g.go.indices, g2.go.indices)
            and np.allclose(g.embedding, g2.embedding))
    p_a = dict(g.params); p_b = dict(p_a, min_score=900)
    src = {k: os.path.join(PRIORS_DIR, v) for k, v in priors.FILES.items()}
    key_differs = (priors._cache_path(CACHE_ROOT, p_a, src)
                   != priors._cache_path(CACHE_ROOT, p_b, src))
    audit["cache"] = {"roundtrip_identical": bool(same),
                      "key_changes_with_params": bool(key_differs)}
    assert same, "cache round-trip is not identical"
    assert key_differs, "cache key ignores a parameter change"
    print("[cache] round-trip identical, key is parameter-sensitive", flush=True)

    audit["elapsed_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(audit, fh, indent=2, sort_keys=True)

    # ---- report
    gr = audit["graph"]
    print(f"\n{'=' * 78}\nPRIOR GRAPH  (STRING v12 >= {MIN_SCORE}, GO true-path propagated)"
          f"\n{'=' * 78}")
    print(f"  nodes {gr['n_nodes']:>7}   undirected edges {gr['n_edges_undirected']:>9}"
          f"   mean degree {gr['degree_mean']:>7}")
    print(f"  components {gr['n_components']:>4}   largest {gr['largest_component']} "
          f"({gr['largest_component_pct']}%)   singletons {gr['singleton_components']}")
    print(f"  degree      p50 {gr['degree']['p50']:>7}  p90 {gr['degree']['p90']:>8}"
          f"  p99 {gr['degree']['p99']:>8}  max {gr['degree']['p100']:>8}")
    print(f"  GO terms {gr['n_go_terms_kept']} kept of {gr['n_go_terms_seen']} seen"
          f"   annotations {gr['n_go_annotations']}"
          f"   genes without GO {gr['genes_without_go']}")
    print(f"  by aspect  {gr['go_terms_by_aspect']}")
    print(f"  terms/gene  p50 {gr['go_terms_per_gene']['p50']:>7}"
          f"  p90 {gr['go_terms_per_gene']['p90']:>8}")

    print(f"\n{'line':<6}{'targets':>9}{'in graph':>12}{'with edge':>12}"
          f"{'with GO':>11}{'both':>11}{'neither':>10}")
    for line, d in audit["lines"].items():
        print(f"{line:<6}{d['n_targets']:>9}"
              f"{d['targets_in_graph']:>8} {d['targets_in_graph_pct']:>3.0f}%"
              f"{d['targets_with_edge']:>8} {d['targets_with_edge_pct']:>3.0f}%"
              f"{d['targets_with_go']:>7} {d['targets_with_go_pct']:>3.0f}%"
              f"{d['targets_with_both']:>7} {d['targets_with_both_pct']:>3.0f}%"
              f"{d['targets_with_neither']:>10}")

    print(f"\n  OFF-PANEL TARGETS -- currently predicted as the mean by every model here")
    for line, d in audit["lines"].items():
        print(f"    {line:<6} {d['off_panel_targets']:>4} off-panel   "
              f"{d['off_panel_reached_by_edge']:>4} reached by STRING "
              f"({d['off_panel_reached_pct']}%)   "
              f"{d['off_panel_with_go']:>4} carry GO")

    print(f"\n  GO EVIDENCE  (annotations / terms / genes annotated / median per gene)")
    for k, v in audit["go_evidence"].items():
        print(f"    {k:<24}{v['annotations']:>10}{v['terms']:>8}"
              f"{v['genes_annotated']:>8}{v['median_terms_per_gene']:>8}")

    print(f"\nwrote {os.path.relpath(OUT, HERE)}  ({audit['elapsed_s']}s)")


if __name__ == "__main__":
    main()
