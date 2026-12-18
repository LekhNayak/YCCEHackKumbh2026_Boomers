"""Compare the donor-informed loop against the donor-free control.

The question this settles: is the Stage 2 gain about the PAIRED SCREEN, or merely about
preferring large-effect perturbations -- something a single-line model could also do?

`magnitude` ranks by the model's own predicted magnitude. In the main benchmark that model
is donor-informed, so `magnitude` cannot separate the two. Here the same policy is run on a
single-line model with the paired screen blanked, so every signal it sees -- features,
predicted magnitude, GP variance -- is donor-free.

Read the two numbers together:
  * if donor-free `magnitude` still clears its own random band, effect-size seeking does not
    need the paired screen, and the Stage 2 claim narrows to the mechanism rather than the
    prior;
  * if it does not, the paired screen is what makes effect size predictable before you
    measure it, and the claim stands as stated.
Either way the random baseline LEVEL is expected to drop, because the Stage 1 transfer gain
carries through the whole curve -- that is a separate effect and is reported separately.
"""
import json, os, sys
import numpy as np

def load(path):
    d = json.load(open(path))
    out = {}
    for st in sorted({r["start_seed"] for r in d["runs"]}):
        rr = [r for r in d["runs"] if r["start_seed"] == st]
        rand = np.array([r["alc_auc_pds_l1"] for r in rr if r["policy"] == "random"])
        pol = {}
        for p in sorted({r["policy"] for r in rr} - {"random"}):
            v = np.array([r["alc_auc_pds_l1"] for r in rr if r["policy"] == p])
            bm = np.mean([r["mean_batch_measurable_frac"] for r in rr if r["policy"] == p])
            pol[p] = {"alc": float(v.mean()), "batch_meas": float(bm)}
        out[st] = {"random_mean": float(rand.mean()),
                   "random_sd": float(rand.std(ddof=1)) if len(rand) > 1 else float("nan"),
                   "n_random": len(rand), "policies": pol}
    return d, out

main_d, main = load("outputs/stage2/K562.json")
ctrl_d, ctrl = load("outputs/stage2_donorfree/K562.json")
assert ctrl_d.get("donor_free") is True, "control file is not marked donor_free"
assert ctrl_d["prior_audit"].get("blanked") is True, "control prior was not blanked"
assert ctrl_d["weights"]["donor"] == 0.0 and ctrl_d["weights"]["centering"] == 0.0, \
    "control weights still give the donor blocks weight"
print("control verified: prior blanked, donor kernel weight 0, centering 0\n")

shared = sorted(set(main) & set(ctrl))
rows = {}
for label, src in (("donor-informed", main), ("donor-free", ctrl)):
    print(f"--- {label}")
    for st in shared:
        s = src[st]
        print(f"   start {st}: random {s['random_mean']:.5f} sd {s['random_sd']:.5f} "
              f"(n={s['n_random']})")
    pols = sorted(set.intersection(*[set(src[st]["policies"]) for st in shared]))
    for p in pols:
        d = [src[st]["policies"][p]["alc"] - src[st]["random_mean"] for st in shared]
        clears = [abs(x) > 0 and x > src[st]["random_sd"]
                  for x, st in zip(d, shared)]
        bm = np.mean([src[st]["policies"][p]["batch_meas"] for st in shared])
        rows[(label, p)] = {"mean_delta": float(np.mean(d)),
                            "starts_clearing": int(sum(clears)), "n_starts": len(d),
                            "batch_measurable": round(float(bm), 4),
                            "per_start": [round(x, 5) for x in d]}
        print(f"      {p:<14} mean d {np.mean(d):+.5f}  clears {sum(clears)}/{len(d)}  "
              f"batch_meas {bm:.3f}  per-start {[round(x,5) for x in d]}")
    print(f"   random ALC level, mean over starts: "
          f"{np.mean([src[st]['random_mean'] for st in shared]):.5f}\n")

lvl_main = float(np.mean([main[st]["random_mean"] for st in shared]))
lvl_ctrl = float(np.mean([ctrl[st]["random_mean"] for st in shared]))
verdict = {
    "random_level_donor_informed": round(lvl_main, 5),
    "random_level_donor_free": round(lvl_ctrl, 5),
    "level_gain_from_paired_screen": round(lvl_main - lvl_ctrl, 5),
    "magnitude_clears_band_donor_informed":
        f"{rows[('donor-informed','magnitude')]['starts_clearing']}/"
        f"{rows[('donor-informed','magnitude')]['n_starts']}",
    "magnitude_clears_band_donor_free":
        f"{rows[('donor-free','magnitude')]['starts_clearing']}/"
        f"{rows[('donor-free','magnitude')]['n_starts']}",
    "magnitude_mean_delta_donor_informed":
        rows[('donor-informed', 'magnitude')]["mean_delta"],
    "magnitude_mean_delta_donor_free": rows[('donor-free', 'magnitude')]["mean_delta"],
    "magnitude_batch_measurable_donor_informed":
        rows[('donor-informed', 'magnitude')]["batch_measurable"],
    "magnitude_batch_measurable_donor_free":
        rows[('donor-free', 'magnitude')]["batch_measurable"],
}
print("VERDICT", json.dumps(verdict, indent=2))
json.dump({"verdict": verdict, "rows": {f"{k[0]}|{k[1]}": v for k, v in rows.items()}},
          open("outputs/donorfree_control.json", "w"), indent=2, default=float)
print("\nwrote outputs/donorfree_control.json")
