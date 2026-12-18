"""Select the deviation gain per cell line under the FULL gate, on `val` only.

Script 14 gated on validation MAE alone and therefore picked 1.55 on both lines.  That was
incomplete: this project's Stage 1 claim is that the model beats both mandatory baselines on
PDS, MAE *and* the DE-direction surrogate simultaneously, and the RPE1 dev numbers show
DE-direction falling below Perturbation-Mean at gain >= 1.4.  A gate that does not include
DES cannot protect that claim.

The rule, fixed before the numbers:

    maximise val PDS-L1
    subject to  val MAE            <= Perturbation-Mean val MAE
          and   val DE-direction   >= Perturbation-Mean val DE-direction

Both constraints are the handbook's mandatory-baseline requirement, not a self-imposed
tolerance.  The gain is selected PER LINE, as the peer project also tunes per line.

Why a gain is legitimate here and the centering argmax was not: centering changes the
COMPOSITION of the prediction (how much of it is the donor anchor), so pushing it up makes
the model a donor copy and MAE explodes.  The gain changes only AMPLITUDE, leaving direction
and composition identical, and the model is measurably under-dispersed against ground truth
(1.65 vs 3.69 on K562), so scaling up moves it toward the truth rather than away.  The
dispersion ratio at the selected gain is reported so that claim is checkable.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vcnext import compat                                     # noqa: E402
from vcnext.serve import build_vcnext_model                   # noqa: E402

GAINS = (1.0, 1.1, 1.2, 1.25, 1.3, 1.4, 1.55, 1.7, 1.85, 2.0)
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
    ev_val, ev_dev = panel_for(val), panel_for(dev)
    pv, pdv = model.predict(val), model.predict(dev)

    def apply_gain(pred, idx, g):
        x = geo.mean + (pred - geo.mean) * g
        good = d.target_col[idx] >= 0
        x[good, d.target_col[idx][good]] = geo.dip
        return x.astype(np.float32)

    base_val, _ = ev_val.score(
        np.broadcast_to(geo.mean, (len(val), len(d.gene_ensg))).copy())
    gate_mae, gate_dir = float(base_val["mae"]), float(base_val["direction_at_de_proxy"])
    print(f"  val gates from Perturbation-Mean: MAE <= {gate_mae:.5f}, "
          f"DE-direction >= {gate_dir:.5f}")

    rows = []
    for g in GAINS:
        sv, _ = ev_val.score(apply_gain(pv, val, g))
        sd, _ = ev_dev.score(apply_gain(pdv, dev, g))
        ok_mae = sv["mae"] <= gate_mae
        ok_dir = sv["direction_at_de_proxy"] >= gate_dir
        rows.append({"gain": g, "val_pds_l1": sv["pds_l1"], "val_mae": sv["mae"],
                     "val_direction": sv["direction_at_de_proxy"],
                     "passes_mae": bool(ok_mae), "passes_des": bool(ok_dir),
                     "passes": bool(ok_mae and ok_dir),
                     "dev_pds_l1": sd["pds_l1"], "dev_pds_cosine": sd["pds_cosine"],
                     "dev_mae": sd["mae"], "dev_direction": sd["direction_at_de_proxy"],
                     "dev_des_overlap": sd["des_overlap_proxy"],
                     "dev_delta_pearson": sd["delta_pearson_degs_proxy"],
                     "dev_dispersion": sd["dispersion_ratio"],
                     "dev_calls": sd["mean_pred_calls"]})
        r = rows[-1]
        flag = "PASS" if r["passes"] else ("mae" if not ok_mae else "DES") + " FAIL"
        print(f"  gain {g:<5} val pds_l1 {sv['pds_l1']:.5f} mae {sv['mae']:.5f} "
              f"dir {sv['direction_at_de_proxy']:.5f}  [{flag}]   "
              f"dev pds_l1 {sd['pds_l1']:.5f} dir {sd['dev_direction'] if False else sd['direction_at_de_proxy']:.5f} "
              f"disp {sd['dispersion_ratio']:.3f}")

    passing = [r for r in rows if r["passes"]]
    pick = max(passing or rows, key=lambda r: r["val_pds_l1"])
    print(f"  >> SELECTED gain {pick['gain']}  "
          f"({'gated' if passing else 'NO GAIN PASSES - falling back'})")
    print(f"     dev: pds_l1 {pick['dev_pds_l1']:.5f}  cos {pick['dev_pds_cosine']:.5f}  "
          f"mae {pick['dev_mae']:.5f}  dir {pick['dev_direction']:.5f}  "
          f"disp {pick['dev_dispersion']:.3f}  calls {pick['dev_calls']:.0f}")
    out[line] = {"gate_val_mae": gate_mae, "gate_val_direction": gate_dir,
                 "selected_gain": pick["gain"], "selected_dev": pick, "rows": rows}

os.makedirs("outputs", exist_ok=True)
json.dump(out, open("outputs/gain_selection.json", "w"), indent=2)
print("\nwrote outputs/gain_selection.json")
