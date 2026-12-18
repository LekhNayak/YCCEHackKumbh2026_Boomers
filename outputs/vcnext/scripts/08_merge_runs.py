"""Merge an extra policy's runs into a line's Stage 2 file.

Used to add the `magnitude` ablation, which was missing from the main benchmark because
the default policy list did not include it. Refuses to merge across a different oracle:
the split seed, dev panel size and both fingerprints must match, or two curves that do not
describe the same experiment would end up on one axis.
"""
import json, sys

main_path, extra_path = sys.argv[1], sys.argv[2]
a = json.load(open(main_path)); b = json.load(open(extra_path))
for k in ("line", "split_seed", "n_dev", "dev_measurable", "weights"):
    if a[k] != b[k]:
        raise SystemExit(f"refusing to merge: {k} differs ({a[k]!r} vs {b[k]!r})")
if a["fingerprints"] != b["fingerprints"]:
    raise SystemExit("refusing to merge: dataset fingerprints differ")
have = {(r["policy"], r["start_seed"], r["acq_seed"]) for r in a["runs"]}
added = [r for r in b["runs"] if (r["policy"], r["start_seed"], r["acq_seed"]) not in have]
starts_a = {r["start_seed"] for r in a["runs"]}
bad = {r["start_seed"] for r in added} - starts_a
if bad:
    raise SystemExit(f"refusing to merge: starting subsets {sorted(bad)} absent from main")
a["runs"].extend(added)
a.setdefault("merged_from", []).append(
    {"path": extra_path, "n_added": len(added),
     "policies": sorted({r["policy"] for r in added})})
json.dump(a, open(main_path, "w"), indent=2, default=float)
print(f"merged {len(added)} runs ({sorted({r['policy'] for r in added})}) into {main_path}")
