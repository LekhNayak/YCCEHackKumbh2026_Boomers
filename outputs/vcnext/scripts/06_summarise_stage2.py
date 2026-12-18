"""Turn the Stage 2 runs into the table and the plots, with the random band visible.

Reporting rules, taken from the research report and followed literally:

* Every policy is compared against ITS OWN start's random mean, and the comparison is
  reported next to the spread of the random seeds at that start.  A margin smaller than
  that spread is reported as inside the band, not as a win.
* Deterministic policies vary by starting subset, never only by acquisition seed, because
  three identical runs would report sd = 0 and overstate significance.
* Curves are never pooled across cell lines or starts.
* Both the full-panel and the measurable-panel ALC-AUC are reported.  The second is the
  falsification test for the null-fraction mechanism: if restricting the panel to targets
  that clear the control noise floor does NOT widen the margins, the mechanism is wrong
  and only the budget-regime explanation survives.
"""
import json, os, sys
import numpy as np

OUT = "outputs/stage2"
rows_all, summary = [], {}

for line in ("K562", "RPE1"):
    path = os.path.join(OUT, f"{line}.json")
    if not os.path.exists(path):
        print(f"skip {line}: no runs yet"); continue
    doc = json.load(open(path))
    runs = doc["runs"]
    starts = sorted({r["start_seed"] for r in runs})
    per_start, pol_names = {}, sorted({r["policy"] for r in runs} - {"random"})

    for st in starts:
        rr = [r for r in runs if r["start_seed"] == st]
        rand = [r for r in rr if r["policy"] == "random"]
        base = {k: np.array([r[k] for r in rand], dtype=float)
                for k in ("alc_auc_pds_l1", "alc_auc_pds_l1_measurable", "alc_auc_neg_mae")}
        per_start[st] = {
            "n_random_seeds": len(rand),
            "random_mean_pds_l1": float(base["alc_auc_pds_l1"].mean()),
            "random_sd_pds_l1": float(base["alc_auc_pds_l1"].std(ddof=1)),
            "random_mean_pds_l1_measurable": float(base["alc_auc_pds_l1_measurable"].mean()),
            "random_sd_pds_l1_measurable": float(base["alc_auc_pds_l1_measurable"].std(ddof=1)),
            "random_mean_batch_measurable": float(np.mean(
                [r["mean_batch_measurable_frac"] for r in rand])),
            "policies": {},
        }
        for p in pol_names:
            pr = [r for r in rr if r["policy"] == p]
            v = np.array([r["alc_auc_pds_l1"] for r in pr], dtype=float)
            vm = np.array([r["alc_auc_pds_l1_measurable"] for r in pr], dtype=float)
            d = float(v.mean() - base["alc_auc_pds_l1"].mean())
            dm = float(vm.mean() - base["alc_auc_pds_l1_measurable"].mean())
            sd = per_start[st]["random_sd_pds_l1"]
            sdm = per_start[st]["random_sd_pds_l1_measurable"]
            per_start[st]["policies"][p] = {
                "n_seeds": len(pr),
                "alc_auc_pds_l1": float(v.mean()),
                "delta_vs_random": round(d, 5),
                "delta_over_random_sd": round(d / sd, 2) if sd > 0 else None,
                "clears_band": bool(d > sd),
                "alc_auc_pds_l1_measurable": float(vm.mean()),
                "delta_vs_random_measurable": round(dm, 5),
                "delta_over_random_sd_measurable": round(dm / sdm, 2) if sdm > 0 else None,
                "clears_band_measurable": bool(dm > sdm),
                "mean_batch_measurable_frac": round(float(np.mean(
                    [r["mean_batch_measurable_frac"] for r in pr])), 4),
            }

    # cross-start aggregate: mean paired difference and how many starts improved
    agg = {}
    for p in pol_names:
        ds = [per_start[st]["policies"][p]["delta_vs_random"] for st in starts]
        dsm = [per_start[st]["policies"][p]["delta_vs_random_measurable"] for st in starts]
        clears = [per_start[st]["policies"][p]["clears_band"] for st in starts]
        clearsm = [per_start[st]["policies"][p]["clears_band_measurable"] for st in starts]
        agg[p] = {
            "mean_delta": round(float(np.mean(ds)), 5),
            "sd_delta_across_starts": round(float(np.std(ds, ddof=1)) if len(ds) > 1 else 0.0, 5),
            "starts_improved": int(sum(d > 0 for d in ds)), "n_starts": len(ds),
            "starts_clearing_random_band": int(sum(clears)),
            "mean_delta_measurable": round(float(np.mean(dsm)), 5),
            "starts_clearing_random_band_measurable": int(sum(clearsm)),
            "mean_batch_measurable_frac": round(float(np.mean(
                [per_start[st]["policies"][p]["mean_batch_measurable_frac"]
                 for st in starts])), 4),
        }
        rows_all.append({"line": line, "policy": p, **agg[p]})

    summary[line] = {
        "n_dev": doc["n_dev"], "dev_measurable": doc["dev_measurable"],
        "control_floor_l2": doc["control_floor_l2"],
        "random_batch_measurable_frac": round(float(np.mean(
            [per_start[st]["random_mean_batch_measurable"] for st in starts])), 4),
        "per_start": per_start, "cross_start": agg,
    }

    print(f"\n================ {line}  (dev {doc['n_dev']}, measurable "
          f"{doc['dev_measurable']})")
    print(f"  random band sd per start: "
          + ", ".join(f"{st}:{per_start[st]['random_sd_pds_l1']:.5f}" for st in starts))
    hdr = (f"  {'policy':<18}{'dALC':>9}{'/sd':>7}{'clears':>8}"
           f"{'dALC(meas)':>12}{'clears':>8}{'batch_meas':>12}")
    print(hdr); print("  " + "-" * (len(hdr) - 2))
    for p in sorted(agg, key=lambda p: -agg[p]["mean_delta"]):
        a = agg[p]
        print(f"  {p:<18}{a['mean_delta']:>+9.5f}"
              f"{'':>7}{a['starts_clearing_random_band']}/{a['n_starts']:<6}"
              f"{a['mean_delta_measurable']:>+12.5f}"
              f"{a['starts_clearing_random_band_measurable']}/{a['n_starts']:<7}"
              f"{a['mean_batch_measurable_frac']:>12.3f}")

    # Per-round MARGINAL gain, not the cumulative curve. The budget phase transition
    # predicts coverage-style policies dominate the early rounds and that an uncertainty
    # policy's per-round increment catches up or crosses only as cumulative n grows. If
    # there is no crossover by round 10, the honest finding is that 200 acquisitions is
    # below the crossover for this problem -- which is an equally strong claim, and the
    # one the research plan said to report if the crossover failed to appear.
    marg = {}
    for p in ["random"] + pol_names:
        rr = [r for r in runs if r["policy"] == p]
        inc = []
        for k in range(1, doc["runs"][0]["curve"][-1]["round"] + 1):
            d = [r["curve"][k]["pds_l1"] - r["curve"][k - 1]["pds_l1"] for r in rr
                 if len(r["curve"]) > k]
            inc.append(round(float(np.mean(d)), 6) if d else None)
        marg[p] = inc
    summary[line]["per_round_marginal_gain_pds_l1"] = marg
    early = {p: float(np.nansum([x for x in v[:5] if x is not None])) for p, v in marg.items()}
    late = {p: float(np.nansum([x for x in v[5:] if x is not None])) for p, v in marg.items()}
    summary[line]["marginal_gain_split"] = {
        "rounds_1_5": {k: round(v, 5) for k, v in early.items()},
        "rounds_6_10": {k: round(v, 5) for k, v in late.items()},
        "uncertainty_crosses_coverage_by_round_10": bool(
            late.get("uncertainty", 0) > late.get("typiclust", 0)
            and early.get("uncertainty", 0) <= early.get("typiclust", 0))
        if "uncertainty" in late and "typiclust" in late else None,
    }
    print("  rounds 1-5 cumulative gain: " + ", ".join(
        f"{k} {v:+.4f}" for k, v in sorted(early.items(), key=lambda kv: -kv[1])))
    print("  rounds 6-10 cumulative gain: " + ", ".join(
        f"{k} {v:+.4f}" for k, v in sorted(late.items(), key=lambda kv: -kv[1])))

json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=2, default=float)
print(f"\nwrote {OUT}/summary.json")
