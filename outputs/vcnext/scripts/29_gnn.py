"""Fit the prior GNN and score it against the mandatory baselines and the shipped model.

THE HONEST COMPARISON. The GNN reads only GO and STRING. It has no expression input at all:
no readout-panel geometry, no paired screen. So the question it has to answer is not "does
it beat vcnext" -- vcnext sees the other Replogle screen, worth a measured +0.0545 PDS -- it
is:

    1. Does it strictly beat Perturbation-Mean?   (the handbook's hard disqualifier)
    2. Does it beat Ridge-Linear?                 (the other mandatory baseline)
    3. Does the GRAPH do anything?                (the ablation below)
    4. Are its errors DECORRELATED from vcnext's? (the only route to an ensemble)

QUESTION 3 IS THE ONE THAT DECIDES WHETHER THIS IS A GNN RESULT OR A GO RESULT. It is
entirely possible to put GO annotations through a graph, score well, and have the graph
contribute nothing -- the GO features alone would have done it. Three arms are fitted on
identical splits to separate the two sources:

    gnn       GO features + 2 hops of message passing over STRING   (both)
    mlp       GO features, ZERO hops, no spectral, no degree        (GO alone, no graph)
    gnn_nogo  spectral + degree + 2 hops, no GO features            (graph alone, no GO)

`gnn - mlp` is what the graph is worth. `gnn - gnn_nogo` is what GO is worth. If `mlp`
matches `gnn`, this is an annotation model with a graph bolted on, and it should be
presented as one.

QUESTION 4 is the one that decides whether it was worth building at all. The bilinear model
in `scripts/22` scored respectably and was still discarded, because its errors correlated
0.890/0.901 with ours -- it knew nothing we did not already know. A model built on a
completely different information source has a real chance of failing that way too, and the
number is reported whichever way it falls.

SELECTION DISCIPLINE. `train` fits the weights, the output basis, the mean and the dip.
`val` picks the stopping epoch, the amplitude gain and the ensemble weight. `dev` is read
once, at the end, for reporting. Nothing is selected on it.

THE AMPLITUDE GAIN, AND WHY THE OBVIOUS RULE IS WRONG. The first version of this script
took the best val PDS among gains whose val MAE did not cross Perturbation-Mean's. That
picked K562 g=4.0 at a val MAE of 0.1164 against a 0.11713 gate -- a margin of 0.0007 -- and
it did not hold: dev MAE came out at 0.11273 against the mean's 0.11260. Selecting at a
boundary does not replicate, which is the same lesson `scripts/16_gain_replication.py`
already taught this project when it rejected K562's 1.55 in favour of 1.4.

The rule used here therefore adds a second, self-anchoring condition:

    val MAE(g) <= Perturbation-Mean's val MAE        (the mandatory gate)
    val MAE(g) <= val MAE(g = 1)                     (amplification must not cost MAE)

The second is what keeps the choice away from the cliff. It says amplification is allowed
only while it is still *free* -- the MAE curve in g is U-shaped, so there is a whole region
where raising the gain improves both PDS and MAE, and the rule stops at the far edge of
that region instead of running on into the part that trades MAE away. `gates_on_dev` in the
output then records, out of sample, whether the choice actually held.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from vcnext import compat                                            # noqa: E402
from vcnext import priors, gnn as gnnmod                             # noqa: E402
from vcnext.evalx import score_block                                 # noqa: E402
from vcnext.serve import build_vcnext_model, SPLIT_SEED              # noqa: E402

PRIORS_DIR = os.path.join(HERE, "..", "data", "priors")
CACHE_ROOT = os.path.join(HERE, "..")
OUT = os.path.join(HERE, "..", "outputs", "gnn.json")
LINES = ("K562", "RPE1")
EPOCHS = int(os.environ.get("VCNEXT_GNN_EPOCHS", "300"))
SEEDS = tuple(int(s) for s in os.environ.get("VCNEXT_GNN_SEEDS", "0,1,2").split(","))
GAINS = (1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.4, 2.8, 3.2, 3.6, 4.0, 5.0, 6.0, 8.0,
         10.0, 12.0, 16.0, 20.0)
WEIGHTS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
#: A blend must beat w = 0 on val by at least this much to be taken seriously. Without it
#: the argmax reports noise: RPE1's val cosine curve is flat (0.6825 at w=0, a dip to 0.6757,
#: then 0.6833 at w=0.9), so an unguarded argmax picked w=0.9 on a +0.0008 margin -- and it
#: duly failed out of sample, 0.6922 -> 0.6587 on dev. K562's margin is +0.0083 and holds.
BLEND_FLOOR = 0.005

#: name -> (layers, use_go, use_spectral, use_degree). See the module docstring.
ARMS = {
    "gnn":      (2, True,  True,  True),
    "mlp":      (0, True,  False, False),
    "gnn_nogo": (2, False, True,  True),
}


def shared_graph():
    """One graph over both screens' targets and panel genes. Cached by `28`."""
    seed, pairs = set(), []
    for line in LINES:
        rec = compat.load(line)
        seed |= set(map(str, rec.target_key)) | set(map(str, rec.gene_ensg))
        pairs += list(zip(map(str, rec.gene_symbol), map(str, rec.gene_ensg)))
        pairs += list(zip(map(str, rec.target_symbol), map(str, rec.target_key)))
    return priors.build_prior_graph(
        sorted(seed), PRIORS_DIR, CACHE_ROOT, min_score=700, include_neighbours=True,
        exclude_iea=False, propagate=True, min_term=5, max_term=500, embedding_dim=64,
        panel_symbols=pairs)


def amplify(pred, mean, cols, dip, g):
    """`mean + (pred - mean) * g`, dip rewritten. Identical in form to `serve.apply_gain`."""
    x = mean[None, :] + (pred - mean[None, :]) * float(g)
    good = cols >= 0
    x[np.flatnonzero(good), cols[good]] = dip
    return x.astype(np.float32)


def pds(pred, true, cols, dist="l1"):
    from virtualcell import metrics as vmetrics
    return vmetrics.perturbation_discrimination_score(
        np.asarray(pred, np.float32), np.asarray(true, np.float32), cols, dist,
        exclusion="panel")["pds"]


def mae(pred, true):
    from virtualcell import metrics as vmetrics
    return vmetrics.mae(np.asarray(pred, np.float32), np.asarray(true, np.float32))


def main():
    t0 = time.time()
    g = shared_graph()
    adj = gnnmod.normalised_adjacency(g)
    print(f"[graph] {g.audit['n_nodes']} nodes, {g.audit['n_edges_undirected']} edges, "
          f"adjacency nnz {adj._nnz()}  ({time.time() - t0:.1f}s)", flush=True)

    # Node features depend only on the graph, so each distinct configuration is built once
    # and shared across lines, seeds and arms. The GO reduction is the expensive part.
    feats, tf = {}, time.time()
    for key in {(a[1], a[2], a[3]) for a in ARMS.values()}:
        use_go, use_spec, use_deg = key
        feats[key] = gnnmod.node_features(g, go_dim=256, use_go=use_go,
                                          use_spectral=use_spec, use_degree=use_deg)
        print(f"[features] go={use_go} spectral={use_spec} degree={use_deg} -> "
              f"{feats[key].shape}  ({time.time() - tf:.1f}s)", flush=True)
        tf = time.time()

    out = {"split_seed": SPLIT_SEED, "epochs": EPOCHS, "seeds": list(SEEDS),
           "arms": {k: dict(zip(("layers", "use_go", "use_spectral", "use_degree"), v))
                    for k, v in ARMS.items()},
           "graph": g.audit, "lines": {}}

    for line in LINES:
        print(f"\n{'#' * 78}\n### {line}\n{'#' * 78}", flush=True)
        # The shipped model is built FIRST and its own splits are reused, so the GNN is
        # fitted and scored on byte-identical partitions. Rebuilding them with a different
        # seed would make every comparison below an artefact of the split.
        vmodel, ctx = build_vcnext_model(line, fit_uncertainty=False)
        rec, sp = ctx["data"], ctx["splits"]
        tr = np.asarray(sp["train_idx"], np.int64)
        va = np.asarray(sp["val_idx"], np.int64)
        dev = np.asarray(sp["dev_idx"], np.int64)
        Y = np.asarray(rec.delta, np.float32)
        cols = np.asarray(rec.target_col, np.int64)
        mean_tr = Y[tr].mean(0)

        from virtualcell import metrics as vmetrics
        sig = vmetrics.significant_gene_mask(Y[dev], rec.control_delta)

        # --- the two mandatory baselines, built exactly as script 27 builds them
        base = {"mean": np.broadcast_to(mean_tr, (len(dev), Y.shape[1])).copy()}
        from virtualcell.baselines import RidgeLinearBaseline
        from virtualcell.challengers import Geometry
        geo = Geometry(tr, Y[tr], cols, rec.target_symbol, max_rank=128)
        base["ridge"] = RidgeLinearBaseline(10.0).fit(geo.x[tr], geo.y).predict(geo.x[dev])
        base["vcnext"] = vmodel.predict(dev)
        gate_val = mae(np.broadcast_to(mean_tr, (len(va), Y.shape[1])), Y[va])

        scores, arms_out, dev_pred, arm_fits = {}, {}, {}, {}
        for name, (layers, use_go, use_spec, use_deg) in ARMS.items():
            fits, per_seed = [], []
            for s in SEEDS:
                ts = time.time()
                fit = gnnmod.fit_gnn(
                    rec, g, sp, rank=64, hidden=128, layers=layers, dropout=0.3,
                    features=feats[(use_go, use_spec, use_deg)], adjacency=adj,
                    epochs=EPOCHS, patience=100, seed=s, threads=6)
                fits.append(fit)
                raw = fit.predict(dev)
                per_seed.append({
                    "seed": s, "best_epoch": fit.best_epoch,
                    "val_cos": round(fit.best_val, 5),
                    "dev_pds_l1_g1": pds(raw, Y[dev], cols[dev], "l1"),
                    "dev_pds_cosine_g1": pds(raw, Y[dev], cols[dev], "cosine")})
                print(f"  [{name}] seed {s}: epoch {fit.best_epoch:>4}, val cos "
                      f"{fit.best_val:.4f}, dev PDS-L1 {per_seed[-1]['dev_pds_l1_g1']:.4f}"
                      f"  ({time.time() - ts:.0f}s)", flush=True)

            def ens_raw(idx, fits=fits):
                """Seed-average the raw predictions, then rewrite the dip once."""
                p = np.mean([f.predict(idx, dip=False) for f in fits], axis=0)
                c = cols[idx]; good = c >= 0
                p[np.flatnonzero(good), c[good]] = fits[0].dip
                return p.astype(np.float32)

            arm_fits[name] = fits
            raw_val, raw_dev = ens_raw(va), ens_raw(dev)
            sweep = []
            for gg in GAINS:
                p = amplify(raw_val, mean_tr, cols[va], fits[0].dip, gg)
                m = mae(p, Y[va])
                sweep.append({"gain": gg, "val_pds_l1": pds(p, Y[va], cols[va], "l1"),
                              "val_pds_cosine": pds(p, Y[va], cols[va], "cosine"),
                              "val_mae": m, "eligible": bool(m <= gate_val)})
            base_g1 = sweep[0]["val_mae"]              # MAE at g = 1, the anchor
            for r in sweep:
                r["no_mae_cost"] = bool(r["val_mae"] <= base_g1)
                r["eligible"] = bool(r["eligible"] and r["no_mae_cost"])
            ok = [r for r in sweep if r["eligible"]] or sweep[:1]
            chosen = max(ok, key=lambda r: r["val_pds_l1"])["gain"]
            if chosen == max(r["gain"] for r in sweep):
                print(f"  [{name}] WARNING: gain pinned at the grid's top ({chosen})",
                      flush=True)

            dev_pred[name] = amplify(raw_dev, mean_tr, cols[dev], fits[0].dip, chosen)
            scores[name] = score_block(dev_pred[name], Y[dev], cols[dev], sig,
                                       rec.control_delta, name)
            arms_out[name] = {"per_seed": per_seed, "gain": chosen, "gain_sweep": sweep,
                              "n_features": int(feats[(use_go, use_spec, use_deg)].shape[1])}
            print(f"  [{name}] gain {chosen} selected on val (MAE gate {gate_val:.5f})",
                  flush=True)

        for n, p in base.items():
            scores[n] = score_block(p, Y[dev], cols[dev], sig, rec.control_delta, n)

        # Out-of-sample replication of the gates, stated rather than left to the eye.
        # `pds_*` are the handbook's hard disqualifier; `mae` is this project's own extra
        # rule and is reported separately so the two are never conflated.
        mref = scores["mean"]
        gates = {}
        for n in list(ARMS):
            gates[n] = {
                "beats_mean_pds_l1": bool(scores[n]["pds_l1"] > mref["pds_l1"]),
                "beats_mean_pds_cosine": bool(scores[n]["pds_cosine"] > mref["pds_cosine"]),
                "beats_mean_mae": bool(scores[n]["mae"] < mref["mae"]),
                "beats_ridge_pds_l1": bool(scores[n]["pds_l1"] > scores["ridge"]["pds_l1"]),
                "mae_margin_vs_mean": round(mref["mae"] - scores[n]["mae"], 6),
            }

        # --- the decisive question: are the errors decorrelated from vcnext's?
        def err(p):
            e = np.asarray(p, np.float32) - Y[dev]
            m = cols[dev] >= 0
            e[np.flatnonzero(m), cols[dev][m]] = 0.0
            return e.ravel()
        ev, eg, em = err(base["vcnext"]), err(dev_pred["gnn"]), err(base["mean"])
        corr = {"gnn_vs_vcnext": round(float(np.corrcoef(eg, ev)[0, 1]), 4),
                "gnn_vs_mean": round(float(np.corrcoef(eg, em)[0, 1]), 4),
                "vcnext_vs_mean": round(float(np.corrcoef(ev, em)[0, 1]), 4),
                "gnn_vs_mlp": round(float(np.corrcoef(eg, err(dev_pred["mlp"]))[0, 1]), 4)}

        # --- and the ensemble it licenses or forbids, weight chosen on val
        vval = vmodel.predict(va)
        gfits = arm_fits["gnn"]                       # the full arm, not the last fitted
        dip = gfits[0].dip
        gval = amplify(np.mean([f.predict(va, dip=False) for f in gfits], axis=0),
                       mean_tr, cols[va], dip, arms_out["gnn"]["gain"])
        wsweep = []
        for w in WEIGHTS:
            p = (1 - w) * vval + w * gval
            c = cols[va]; good = c >= 0
            p[np.flatnonzero(good), c[good]] = dip
            wsweep.append({"w": w, "val_pds_l1": pds(p, Y[va], cols[va], "l1"),
                           "val_pds_cosine": pds(p, Y[va], cols[va], "cosine"),
                           "val_mae": mae(p, Y[va])})
        chosen_w, blend_margin = {}, {}
        for tag, key in (("ensemble_l1", "val_pds_l1"), ("ensemble_cos", "val_pds_cosine")):
            top = max(wsweep, key=lambda r: r[key])
            margin = top[key] - wsweep[0][key]          # against the pure shipped model
            blend_margin[tag] = round(margin, 5)
            w = top["w"] if margin >= BLEND_FLOOR else 0.0
            chosen_w[tag] = w
            if top["w"] != w:
                print(f"  blend {tag}: argmax w={top['w']} rejected, val margin "
                      f"{margin:+.5f} < floor {BLEND_FLOOR}; falling back to w=0", flush=True)
            pe = (1 - w) * base["vcnext"] + w * dev_pred["gnn"]
            c = cols[dev]; good = c >= 0
            pe[np.flatnonzero(good), c[good]] = dip
            scores[tag] = score_block(pe, Y[dev], cols[dev], sig, rec.control_delta,
                                      f"vcnext+gnn w={w}")
        wbest = chosen_w["ensemble_l1"]

        in_graph = g.index_of(np.asarray(rec.target_key, str))
        out["lines"][line] = {
            "n_train": int(len(tr)), "n_val": int(len(va)), "n_dev": int(len(dev)),
            "mae_gate_val": round(gate_val, 6), "arms": arms_out,
            "weight_sweep": wsweep, "ensemble_weight": chosen_w,
            "blend_margin_on_val": blend_margin, "blend_floor": BLEND_FLOOR,
            "error_correlation": corr, "scores": scores, "gates_on_dev": gates,
            "dev_targets_with_edge": int((g.degree[in_graph[dev]] > 0).sum()),
            "dev_off_panel": int((cols[dev] < 0).sum()),
        }

        print(f"\n  {'model':<10}{'PDS cos':>10}{'PDS L1':>10}{'MAE':>10}"
              f"{'DES':>9}{'dPears':>9}{'disp':>8}")
        for n in ("gnn", "mlp", "gnn_nogo", "mean", "ridge", "vcnext",
                  "ensemble_l1", "ensemble_cos"):
            s = scores[n]
            print(f"  {n:<10}{s['pds_cosine']:>10.4f}{s['pds_l1']:>10.4f}"
                  f"{s['mae']:>10.4f}{s['des_surrogate']:>9.4f}"
                  f"{s['delta_pearson_degs']:>9.4f}{s['dispersion']:>8.2f}")
        print(f"  graph is worth (gnn - mlp): PDS-L1 "
              f"{scores['gnn']['pds_l1'] - scores['mlp']['pds_l1']:+.4f}, cosine "
              f"{scores['gnn']['pds_cosine'] - scores['mlp']['pds_cosine']:+.4f}")
        print(f"  GO is worth (gnn - gnn_nogo): PDS-L1 "
              f"{scores['gnn']['pds_l1'] - scores['gnn_nogo']['pds_l1']:+.4f}, cosine "
              f"{scores['gnn']['pds_cosine'] - scores['gnn_nogo']['pds_cosine']:+.4f}")
        for n, gt in gates.items():
            flags = " ".join(k.replace("beats_", "") for k, v in gt.items()
                             if isinstance(v, bool) and v)
            miss = " ".join(k.replace("beats_", "!") for k, v in gt.items()
                            if isinstance(v, bool) and not v)
            print(f"  [{n}] dev gates PASS: {flags or 'none'}"
                  + (f"   FAIL: {miss}" if miss else ""))
        print(f"  error correlation: {corr}", flush=True)

    out["elapsed_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=2, sort_keys=True, default=float)
    print(f"\nwrote {os.path.relpath(OUT, HERE)}  ({out['elapsed_s']}s)")


if __name__ == "__main__":
    main()
