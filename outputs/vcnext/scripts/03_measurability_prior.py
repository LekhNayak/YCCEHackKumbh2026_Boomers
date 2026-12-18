"""Can the paired screen predict which targets are worth spending budget on?

The research report's diagnosis of the K562 null result: 52.9% of K562 targets do not
move above the control noise floor, so a large share of every acquisition batch is spent
on perturbations whose response cannot be measured, which compresses the margin between
any policy and random.  Robinson et al. (2024) give the correction -- weight acquisition
by the probability of observing a usable label -- but it needs a predictor of that
probability that does not read the label.

The donor screen is exactly such a predictor, IF effect strength is partly shared across
cell lines.  This script measures whether it is.
"""
import json, os, sys
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vcnext import compat
from vcnext.transfer import build_donor_prior
from vcnext.evalx import null_floor_mask

lines = {"K562": compat.load("K562"), "RPE1": compat.load("RPE1")}
out = {}
for rec_name, don_name in (("K562", "RPE1"), ("RPE1", "K562")):
    rec, don = lines[rec_name], lines[don_name]
    prior = build_donor_prior(rec, don, rank=64)
    measurable, floor = null_floor_mask(rec.delta, rec.control_delta)
    eff = np.linalg.norm(rec.delta, axis=1)
    have = prior.have
    s = prior.strength

    r = {
        "n_targets": int(len(eff)),
        "unmeasurable_frac": round(float(1 - measurable.mean()), 4),
        "control_floor_l2": round(floor, 4),
        "targets_with_donor_frac": round(float(have.mean()), 4),
    }
    # Spearman between donor strength and recipient effect size / measurability
    r["spearman_donor_strength_vs_recipient_effect"] = round(float(
        stats.spearmanr(s[have], eff[have]).statistic), 4)
    r["pointbiserial_donor_strength_vs_measurable"] = round(float(
        stats.spearmanr(s[have], measurable[have].astype(float)).statistic), 4)

    # Practical form: if you rank candidates by donor strength and take the top k,
    # what fraction of the batch is measurable, versus a random draw?
    order = np.argsort(-s[have])
    m = measurable[have]
    base = float(m.mean())
    r["measurable_rate_random"] = round(base, 4)
    for k in (200, 400, 800):
        k = min(k, len(order))
        r[f"measurable_rate_top{k}_by_donor_strength"] = round(float(m[order[:k]].mean()), 4)
    # bottom, to show the ranking is informative in both directions
    r["measurable_rate_bottom200_by_donor_strength"] = round(
        float(m[order[-200:]].mean()), 4)

    # AUC of donor strength as a measurability classifier
    from sklearn.metrics import roc_auc_score
    r["auc_donor_strength_predicts_measurable"] = round(float(
        roc_auc_score(m, s[have])), 4)

    # Contrast: the within-line alternative a single-line pipeline would have to use --
    # nothing.  Effect size of an unseen target is not observable before you measure it.
    out[rec_name] = r
    print(rec_name, json.dumps(r, indent=2), flush=True)

os.makedirs("outputs", exist_ok=True)
json.dump(out, open("outputs/measurability_prior.json", "w"), indent=2)
