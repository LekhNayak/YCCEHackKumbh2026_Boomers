"""Score this project's model with the PEER PROJECT'S OWN evaluator, and compare.

Every previous comparison in this repository used `virtualcell.metrics` through a local
`score_block`.  That is the same metric code, but not the same evaluator object.  The peer
project's Phase 3.0 report is produced by `virtualcell.phase27.evaluator.Evaluator`, which
adds its native DE-overlap proxies and a dispersion diagnostic.  To remove any possibility
that a margin is an artefact of two scoring paths, this script builds THAT evaluator on the
dev panel and pushes this model's predictions through it, then reads the peer's own recorded
dev scores (outputs/phase30/run_.../<line>/scores.json) for the comparison column.

Nothing in the peer repository is written to or modified; its evaluator and its recorded
results are read only.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vcnext import compat                                     # noqa: E402  (sets sys.path)
from vcnext.serve import build_vcnext_model, WEIGHTS          # noqa: E402

PEER = compat.PEER_ROOT
RUN = "outputs/phase30/run_20261218T103835Z"
KEYS = ["pds_cosine", "pds_l1", "mae", "des_overlap_proxy", "des_offtarget_proxy",
        "direction_at_de_proxy", "delta_pearson_degs_proxy", "dispersion_ratio",
        "mean_pred_calls"]
HIGHER_IS_BETTER = {"pds_cosine": 1, "pds_l1": 1, "mae": -1, "des_overlap_proxy": 1,
                    "des_offtarget_proxy": 1, "direction_at_de_proxy": 1,
                    "delta_pearson_degs_proxy": 1}
out = {}

for line in ("K562", "RPE1"):
    print(f"\n################ {line}")
    model, ctx = build_vcnext_model(line)
    d, sp = ctx["data"], ctx["splits"]
    dev = np.asarray(sp["dev_idx"], dtype=np.int64)

    # The peer's evaluator, constructed exactly as its own PredictionService does.
    from virtualcell.phase27.evaluator import ControlNull, Evaluator
    panel = Evaluator(d.target_key[dev], d.gene_ensg, d.target_col[dev],
                      d.delta[dev], ControlNull(d.control_delta))
    mine, _ = panel.score(model.predict(dev))

    peer = json.load(open(os.path.join(PEER, RUN, line, "scores.json")))
    rows = []
    for k in KEYS:
        v_me = mine.get(k)
        rows.append({"metric": k, "vcnext": v_me,
                     **{n: peer.get(n, {}).get(k) for n in
                        ("phase30", "phase26", "mean", "ridge", "truth")}})
    out[line] = {"n_dev": int(len(dev)), "evaluator": "virtualcell.phase27.evaluator",
                 "peer_run": RUN, "weights": dict(WEIGHTS.__dict__), "rows": rows}

    w = 26
    print(f"  {'metric':<26}{'vcnext':>11}{'phase30':>11}{'phase26':>11}"
          f"{'mean':>11}{'truth':>11}   verdict")
    for r in rows:
        def f(x):
            return "   —" if x is None else f"{x:>11.5f}"
        verdict = ""
        s = HIGHER_IS_BETTER.get(r["metric"])
        if s and r["vcnext"] is not None and r["phase30"] is not None:
            diff = (r["vcnext"] - r["phase30"]) * s
            verdict = ("vcnext" if diff > 0 else "phase30") + f" by {abs(diff):.5f}"
        print(f"  {r['metric']:<26}{f(r['vcnext'])}{f(r['phase30'])}{f(r['phase26'])}"
              f"{f(r['mean'])}{f(r['truth'])}   {verdict}")

    # Sanity: the peer's own baseline must reproduce under this evaluator.
    mean_pred = np.broadcast_to(ctx["geometry"].mean, (len(dev), len(d.gene_ensg))).copy()
    base, _ = panel.score(mean_pred)
    agree = abs(base["mae"] - peer["mean"]["mae"])
    print(f"  [check] Perturbation-Mean MAE via this evaluator {base['mae']:.8f} vs peer "
          f"recorded {peer['mean']['mae']:.8f}  (|diff| {agree:.2e})")
    out[line]["baseline_agreement_mae_abs_diff"] = float(agree)

os.makedirs("outputs", exist_ok=True)
json.dump(out, open("outputs/peer_evaluator_comparison.json", "w"), indent=2)
print("\nwrote outputs/peer_evaluator_comparison.json")
