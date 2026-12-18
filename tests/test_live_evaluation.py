from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import numpy as np
from virtualcell.simulation.evaluation import EvaluationPanel, summarize

class Data:
    delta = np.array([[1.,0.,-1.],[0.,2.,-1.],[1.,-1.,0.]])
    target_col = np.array([0,1,2])
    control_delta = np.zeros((12,3))


def test_panel_copies_and_uncertainty_json():
    d = Data()
    d.delta = d.delta.copy()
    panel = EvaluationPanel(d, [0,1,2])
    d.delta[:] = 9
    pred = np.array([[.8,0,-.8],[0,1.8,-.8],[.8,-.8,0.]])
    out = panel.score(pred, raw=[.1,.2,.3], calibrated=[.2,.3,.4])
    assert out["metadata"]["label_status"] == "held_out"
    assert out["uncertainty"]["raw"]["scatter"]
    assert out["pds"] is not None
    assert out["n_scored"] == 0


def test_summary_full_curve_excludes_round_zero():
    curves = {"selected":[-99]+[.1*i for i in range(1,11)],
              "random:0":[-99]+[.05*i for i in range(1,11)],
              "random:1":[-99]+[.07*i for i in range(1,11)],
              "ridge":[-99]+[.04*i for i in range(1,11)], "mean":[-99]+[.03*i for i in range(1,11)]}
    out = summarize(curves)
    assert out["complete"] and len(out["average_rounds_1_10"]) == 5
    assert out["alc_auc"]["selected"] == .55
    assert out["pds_gain_auc_absolute"] > 0


def test_partial_has_no_final_auc():
    out = summarize({"selected":[0,.2,.4], "random:0":[0,.1,.2]})
    assert out["n_rounds"] == 2 and not out["complete"]
    assert "final" not in out and "average_rounds_1_10" not in out
