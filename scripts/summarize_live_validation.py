"""Aggregate benchmark_live_demo.py outputs across development split seeds.

Reads <root>/<model>_<seed>/benchmark.json and writes <root>/summary.json (new file).
"""
import argparse
import json
from pathlib import Path

import numpy as np


def optional_mean(rows, key):
    values = [row[key] for row in rows if row[key] is not None]
    return float(np.mean(values)) if values else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--extra", type=Path, nargs="*", default=[], help="more benchmark.json files")
    p.add_argument("--output", type=Path, help="New summary JSON, defaults to root/summary.json")
    args = p.parse_args()
    rows = []
    for path in [*sorted(args.root.glob("*/benchmark.json")), *args.extra]:
        rows += json.loads(path.read_text(encoding="utf-8"))
    if not rows:
        p.error("No benchmark records found")
    out, seen = {}, set()
    for r in rows:
        c = r["config"]
        rand = [v for k, v in r["final_pds"].items() if k.startswith("random:")]
        group = (c["model"], c.get("ensemble", "dynamic"), c["policy"], c["dataset"], c.get("split_mode", "random"),
                 c["start_seed"], tuple(c["random_seeds"]))
        if (group, c["split_seed"]) in seen:
            p.error("Duplicate benchmark split within one protocol")
        seen.add((group, c["split_seed"]))
        out.setdefault(group, []).append(dict(
            seed=c["split_seed"], gain=r["gain"], alc=r["alc_auc"]["selected"], rand_alc=r["random_mean"], rand_sd=r["random_sd"], seconds=r["seconds"],
            final_gain=r["final_pds"]["selected"]-float(np.mean(rand)),
            ridge_gap=r["alc_auc"]["selected"]-r["alc_auc"]["ridge"],
            rho_raw=r["final_spearman"]["raw"], rho_cal=r["final_spearman"]["calibrated"]))
    table = []
    for (model, ensemble, policy, line, mode, start, random_seeds), v in sorted(out.items()):
        g = np.array([x["gain"] for x in v])
        fg = np.array([x["final_gain"] for x in v])
        sd = np.array([x["rand_sd"] for x in v], dtype=float)
        table.append(dict(
            split_mode=mode, start_seed=start, random_seeds=list(random_seeds),
            model=model, ensemble=ensemble, policy=policy, dataset=line, n_split_seeds=len(v), seeds=[x["seed"] for x in v],
            selected_alc_mean=float(np.mean([x["alc"] for x in v])),
            random_alc_mean=float(np.mean([x["rand_alc"] for x in v])),
            alc_gain_mean=g.mean(), alc_gain_sd=g.std(ddof=1) if len(g) > 1 else None,
            alc_gain_min=g.min(), alc_gain_max=g.max(), n_positive=int((g > 0).sum()),
            n_gain_above_random_sd=int((g > sd).sum()) if np.isfinite(sd).all() else None,
            mean_random_sd=optional_mean(v, "rand_sd"),
            final_pds_gain_mean=fg.mean(), n_final_positive=int((fg > 0).sum()),
            ridge_gap_mean=float(np.mean([x["ridge_gap"] for x in v])),
            rho_raw_mean=optional_mean(v, "rho_raw"),
            rho_cal_mean=optional_mean(v, "rho_cal"),
            rho_raw=[x["rho_raw"] for x in v], rho_cal=[x["rho_cal"] for x in v],
            seconds_mean=float(np.mean([x["seconds"] for x in v])), per_seed=v))
    dest = args.output or args.root/"summary.json"
    with dest.open("x", encoding="utf-8") as f:
        json.dump(table, f, indent=2, allow_nan=False, default=float)
    for t in table:
        print({k: (round(x, 5) if isinstance(x, float) else x) for k, x in t.items()
               if k not in ("per_seed", "rho_raw", "rho_cal", "seeds")})


if __name__ == "__main__":
    main()
