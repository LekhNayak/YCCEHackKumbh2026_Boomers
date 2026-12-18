"""Manage a resumable, local two-dataset comparison. Status never launches work."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
from statistics import mean, stdev
import sys

from phase25_jobs import ROOT, LINES, now, read, status, supervise, write

BASE = ROOT/"outputs/ensemble_sweep"


def manifest():
    files = [ROOT/"configs/phase26.json", ROOT/"configs/ensemble_sweep.json",
             Path(__file__), ROOT/"scripts/run_ensemble_sweep.py",
             *sorted((ROOT/"src/virtualcell").rglob("*.py"))]
    return {"protocol": read(ROOT/"configs/ensemble_sweep.json"),
            "sources": {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in files}}


def write_csv(path, rows):
    temp = path.with_suffix(".writing")
    with temp.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def report(folder, lines=LINES):
    """Report all splits and keep the previously seen versus fresh comparisons separate."""
    rows = []
    for line in lines:
        for path in sorted((folder/line).glob("split_*.json")):
            rows.extend(read(path)["rows"])
    if not rows:
        return
    groups = defaultdict(list)
    for row in rows:
        for cohort in ("all", row["cohort"]):
            groups[row["dataset"], cohort, row["ensemble"]].append(row)
    table = []
    for (line, cohort, ensemble), group in sorted(groups.items()):
        def avg(k):
            values = [r[k] for r in group if r[k] is not None]
            return mean(values) if values else None
        def sd(k):
            return stdev(r[k] for r in group) if len(group) > 1 else None
        table.append(dict(dataset=line, cohort=cohort, ensemble=ensemble, n=len(group),
                          mean_mlp=avg("mlp"), pds_auc=avg("pds_auc"), vs_dynamic=avg("vs_dynamic"),
                          vs_dynamic_sd=sd("vs_dynamic"), gain_vs_dynamic=avg("gain_vs_dynamic"),
                          beats_dynamic=sum(r["vs_dynamic"] > 0 for r in group),
                          ties_dynamic=sum(r["vs_dynamic"] == 0 for r in group),
                          random_auc=avg("random_auc"), gain=avg("gain"), gain_sd=sd("gain"),
                          beats_random=sum(r["gain"] > 0 for r in group),
                          ridge_auc=avg("ridge_auc"), mae_auc=avg("mae_auc"),
                          final_pds=avg("final_pds"), final_gain=avg("final_gain"),
                          final_mae=avg("final_mae"), rho=avg("rho"),
                          sign_proxy=avg("sign_proxy"), pearson_proxy=avg("pearson_proxy")))
    dest = folder/lines[0] if len(lines)==1 else folder
    write_csv(dest/"per_seed.csv", rows)
    write_csv(dest/"summary.csv", table)
    write(dest/"summary.json", table)
    blocks = ["# Live ensemble comparison", "",
              f"Completed {len(rows)} configuration and split combinations across the listed datasets.",
              "Each row averages paired ten-round PDS curves. Random uses five matched seeds per mixture.",
              "The gap compares each mixture with its own Random mean. The change in gap subtracts the dynamic gap.",
              "Fresh and previously inspected splits are separate. Larger PDS and smaller MAE are better.", ""]
    for line in lines:
        for cohort in ("fresh", "historical", "all"):
            subset = [r for r in table if r["dataset"] == line and r["cohort"] == cohort]
            if not subset:
                continue
            blocks += [f"## {line} / {cohort}", "",
                       "| Ensemble | Splits | PDS ALC-AUC | vs dynamic | Random | Gap | Gap change | Wins vs Random | MAE ALC-AUC |",
                       "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for r in sorted(subset, key=lambda item: -item["pds_auc"]):
                blocks.append("| {ensemble} | {n} | {pds_auc:.6f} | {vs_dynamic:+.6f} | "
                              "{random_auc:.6f} | {gain:+.6f} | {gain_vs_dynamic:+.6f} | "
                              "{beats_random}/{n} | {mae_auc:.6f} |".format(**r))
            blocks.append("")
    (dest/"comparison.md").write_text("\n".join(blocks), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["start", "resume", "status", "report"])
    p.add_argument("--run")
    p.add_argument("--sequential", action="store_true")
    args = p.parse_args()
    name = args.run or (now().strftime("run_%Y%m%dT%H%M%SZ") if args.action == "start"
                        else read(BASE/"latest.json").get("run"))
    if not name or not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        p.error("No valid run selected")
    folder = BASE/name
    if args.action == "status":
        return status(folder)
    if args.action == "report":
        return report(folder)
    if args.action == "start":
        folder.mkdir(parents=True, exist_ok=False)
        write(folder/"manifest.json", manifest())
    elif read(folder/"manifest.json") != manifest():
        p.error("Run is missing or sources changed. Start a new run.")
    print(f"Run directory {folder}", flush=True)
    code = supervise(folder, args.sequential, worker="run_ensemble_sweep.py")
    report(folder)
    log = read(folder/"job.json")
    log["report"] = "comparison.md" if (folder/"comparison.md").exists() else None
    write(folder/"job.json", log)
    sys.exit(code)


if __name__ == "__main__":
    main()
