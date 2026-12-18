"""Does this model have the headroom the peer's dispersion gain exploited?

The peer's Phase 3.0 report names dispersion calibration as "the whole story": every
family reproduced only 15-36% of the true response magnitude, and a validation-selected
deviation gain recovered most of its PDS improvement.  Measured against its own evaluator,
the peer is better calibrated on magnitude than this model is -- dispersion 2.046 vs 1.648
on K562 against a truth of 3.691, and 195 predicted DE calls vs 93 against a truth of 541.

So the fair question is whether the same correction helps here, or whether this model's
advantage already comes from somewhere the gain cannot add to.

Protocol, matching the peer's: the gain is swept and selected on `val`, NOT on `dev`.
`dev` is scored once per candidate for reporting only, and the selection rule is stated
before the numbers -- maximise val PDS-L1 subject to val MAE no worse than the
Perturbation-Mean baseline, the same gate this project used for the centering coefficient.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vcnext import compat                                     # noqa: E402
from vcnext.serve import build_vcnext_model                   # noqa: E402

GAINS = (1.0, 1.1, 1.25, 1.4, 1.55, 1.7, 1.85, 2.0, 2.2)
out = {}

for line in ("K562", "RPE1"):
    print(f"\n################ {line}")
    model, ctx = build_vcnext_model(line, gain=1.0)   # sweep from the RAW model
    d, sp, geo = ctx["data"], ctx["splits"], ctx["geometry"]
    from virtualcell.phase27.evaluator import ControlNull, Evaluator

    def panel_for(idx):
        return Evaluator(d.target_key[idx], d.gene_ensg, d.target_col[idx],
                         d.delta[idx], ControlNull(d.control_delta))

    val = np.asarray(sp["val_idx"], dtype=np.int64)
    dev = np.asarray(sp["dev_idx"], dtype=np.int64)
    pv, pd_ = model.predict(val), model.predict(dev)
    ev_val, ev_dev = panel_for(val), panel_for(dev)

    # Gain multiplies the DEVIATION from the fitted mean, leaving the mean profile intact,
    # and the target's own transcript is restored to the training dip afterwards so the
    # gain cannot distort the one column PDS excludes.
    def apply_gain(pred, idx, g):
        x = geo.mean + (pred - geo.mean) * g
        good = d.target_col[idx] >= 0
        x[good, d.target_col[idx][good]] = geo.dip
        return x.astype(np.float32)

    gate_mae = float(ev_val.score(
        np.broadcast_to(geo.mean, (len(val), len(d.gene_ensg))).copy())[0]["mae"])
    rows = []
    for g in GAINS:
        sv, _ = ev_val.score(apply_gain(pv, val, g))
        sd, _ = ev_dev.score(apply_gain(pd_, dev, g))
        rows.append({"gain": g, "val_pds_l1": sv["pds_l1"], "val_mae": sv["mae"],
                     "val_passes_gate": bool(sv["mae"] <= gate_mae),
                     "dev_pds_l1": sd["pds_l1"], "dev_pds_cosine": sd["pds_cosine"],
                     "dev_mae": sd["mae"], "dev_dispersion": sd["dispersion_ratio"],
                     "dev_mean_pred_calls": sd["mean_pred_calls"],
                     "dev_direction_at_de": sd["direction_at_de_proxy"]})
        print(f"  gain {g:<5} | val pds_l1 {sv['pds_l1']:.5f} mae {sv['mae']:.5f}"
              f" {'gate OK ' if rows[-1]['val_passes_gate'] else 'gate FAIL'}"
              f" | dev pds_l1 {sd['pds_l1']:.5f} cos {sd['pds_cosine']:.5f}"
              f" mae {sd['mae']:.5f} disp {sd['dispersion_ratio']:.3f}"
              f" calls {sd['mean_pred_calls']:.0f}")

    passing = [r for r in rows if r["val_passes_gate"]]
    pick = max(passing or rows, key=lambda r: r["val_pds_l1"])
    ungated = max(rows, key=lambda r: r["val_pds_l1"])
    print(f"  >> val gate MAE ceiling {gate_mae:.5f} (Perturbation-Mean)")
    print(f"  >> SELECTED gain {pick['gain']} (gated)   ungated val argmax "
          f"{ungated['gain']}")
    print(f"  >> at the selected gain: dev pds_l1 {pick['dev_pds_l1']:.5f} "
          f"(gain 1.0 was {rows[0]['dev_pds_l1']:.5f}), dev mae {pick['dev_mae']:.5f} "
          f"(was {rows[0]['dev_mae']:.5f})")
    out[line] = {"gate_mae": gate_mae, "selected_gain": pick["gain"],
                 "ungated_val_argmax_gain": ungated["gain"], "rows": rows,
                 "truth_dispersion": None}

os.makedirs("outputs", exist_ok=True)
json.dump(out, open("outputs/dispersion_gain.json", "w"), indent=2)
print("\nwrote outputs/dispersion_gain.json")
