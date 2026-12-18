"""Run this project's model THROUGH the peer project's inference engine, and lock shapes.

Two jobs:

1. Conformance.  Prove the paired-screen model satisfies every contract the engine
   enforces -- index validation, blocked training/final rows, output shape and dtype,
   fingerprint binding -- by exercising the engine's own `PredictorAdapter`, not a
   reimplementation of it.  A failure here is a real integration failure.

2. Shape lock.  Emit one real payload per response type to
   outputs/inference_contract.json, so a dashboard can be written against measured
   shapes instead of a prose description.  Arrays are truncated in the written sample
   but their true lengths are recorded.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vcnext.serve import build_vcnext_model, VERSION                 # noqa: E402

OK, FAIL = [], []


def check(name, cond, detail=""):
    (OK if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


def head(x, n=4):
    a = np.asarray(x)
    return [round(float(v), 6) for v in a.ravel()[:n]]


contract = {"producer": VERSION, "engine": "virtualcell.inference.PredictorAdapter",
            "lines": {}}

for line in ("K562", "RPE1"):
    print(f"\n########## {line}")
    model, ctx = build_vcnext_model(line)
    sp, meta = ctx["splits"], model.metadata
    dev = np.asarray(sp["dev_idx"], dtype=np.int64)
    q = dev[:5]
    nf = meta["n_features"]

    print(" -- metadata")
    check("metadata carries name/version/kind",
          {"name", "version", "kind"} <= set(meta), meta["kind"])
    check("fingerprint bound to the archive",
          meta["fingerprint"] == ctx["data"].fingerprint, meta["fingerprint"])
    check("n_features equals panel width", nf == len(ctx["gene_ensg"]), str(nf))
    check("uncertainty declared", meta["uncertainty"] == "calibrated estimated MAE")

    print(" -- predict")
    delta = model.predict(q)
    check("predict shape (n, n_features)", delta.shape == (len(q), nf), str(delta.shape))
    check("predict dtype float32", delta.dtype == np.float32)
    check("predict all finite", bool(np.isfinite(delta).all()))

    print(" -- engine-enforced refusals")
    for label, bad in (("training row refused", np.asarray(sp["train_idx"][:3])),
                       ("final row refused", np.asarray(sp["final_idx"][:3])),
                       ("duplicate index refused", np.array([dev[0], dev[0]])),
                       ("out-of-range index refused", np.array([10 ** 9])),
                       ("empty query refused", np.array([], dtype=np.int64))):
        try:
            model.predict(bad)
            check(label, False, "accepted when it should have raised")
        except ValueError:
            check(label, True)

    print(" -- members and uncertainty")
    mem = model.predict_members(q)
    check("members present", set(mem) == {"transfer_anchor", "context_kernel"},
          ",".join(sorted(mem)))
    check("each member (n, n_features)",
          all(v.shape == (len(q), nf) for v in mem.values()))
    d2, sigma, signals = model.predict_with_uncertainty(q)
    check("sigma is (n,)", sigma is not None and sigma.shape == (len(q),))
    check("sigma non-negative", bool((sigma >= 0).all()))
    check("every signal is (n,)", all(v.shape == (len(q),) for v in signals.values()),
          f"{len(signals)} signals")
    check("predict and predict_with_uncertainty agree",
          float(np.abs(delta - d2).max()) == 0.0)

    print(" -- determinism")
    check("repeat call is bit-identical",
          float(np.abs(model.predict(q) - delta).max()) == 0.0)

    contract["lines"][line] = {
        "model_metadata": {k: v for k, v in meta.items()},
        "partitions": {k: int(len(sp[f"{k}_idx"]))
                       for k in ("train", "val", "calib", "dev", "final")},
        "queryable_partitions": ["val", "calib", "dev"],
        "blocked_partitions": ["train", "final"],
        "predict": {
            "shape": [f"len(idx)={len(q)}", f"n_features={nf}"],
            "dtype": "float32", "units": "z-normalised shift vs non-targeting controls",
            "sample_row_head": head(delta[0], 6),
        },
        "feature_order": {
            "length": nf, "id_type": "ensembl",
            "head": [str(x) for x in ctx["gene_ensg"][:4]],
            "symbol_head": [str(x) for x in ctx["gene_symbol"][:4]],
            "note": "identical in every response; cache client-side",
        },
        "targets": {
            "n": int(len(ctx["target_key"])),
            "key_head": [str(x) for x in ctx["target_key"][:3]],
            "symbol_head": [str(x) for x in ctx["target_symbol"][:3]],
            "note": "join on target_key, never on symbol or ensembl alone",
        },
        "predict_members": {
            "keys": sorted(mem), "shape_each": [f"len(idx)={len(q)}", f"n_features={nf}"],
            "semantics": "ADDITIVE decomposition (donor-only vs recipient-only); "
                         "members do NOT average to predict()",
        },
        "predict_with_uncertainty": {
            "returns": ["delta (n, n_features)", "sigma (n,)", "signals dict[str, (n,)]"],
            "sigma_meaning": "calibrated estimated MEAN ABSOLUTE ERROR per target, "
                             "in delta units; fitted on the calib partition",
            "signal_keys": sorted(signals),
            "sample_sigma": head(sigma, 5),
            "display_rules": [
                "coarse three-band hint only; never gate a decision on it",
                "do NOT surface `distance` as reliability - it is NEGATIVELY "
                "correlated with error on both lines",
                "sigma tracks effect size; `gp_posterior_variance` is the epistemic one",
            ],
        },
    }

print("\n================ summary")
print(f"  {len(OK)} passed, {len(FAIL)} failed")
if FAIL:
    for f in FAIL:
        print(f"    FAILED: {f}")
os.makedirs("outputs", exist_ok=True)
json.dump(contract, open("outputs/inference_contract.json", "w"), indent=2)
print("  wrote outputs/inference_contract.json")
sys.exit(1 if FAIL else 0)
