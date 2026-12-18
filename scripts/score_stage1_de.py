"""Optional cell-eval2 overlap adapter for matched, independently computed DE tables."""
from pathlib import Path
import argparse
import json
import math

import cell_eval2
from cell_eval2.de import prepare_de
from cell_eval2.metrics.de import de_overlap
import polars as pl


def score_paired_de(real, pred):
    """Inputs must contain all target-feature pairs, including nonsignificant ones."""
    prepared = prepare_de(pred, real, control="non-targeting", p_adj_threshold=.05)
    keys = ["target", "feature"]
    for frame in (prepared.real_df, prepared.pred_df):
        if (frame.height == 0 or any(frame[k].null_count() for k in keys) or
                frame["p_adj"].null_count() or not frame["p_adj"].is_finite().all() or
                not frame["p_adj"].is_between(0.,1.).all() or
                frame["log2_fold_change"].null_count() or
                not frame["log2_fold_change"].is_finite().all()):
            raise ValueError("Expected complete paired tables with valid adjusted p values")
    a, b = [t.select(keys).sort(keys) for t in (prepared.real_df, prepared.pred_df)]
    if not a.equals(b):
        raise ValueError("Unmatched DE table target/feature pairs")
    scores = de_overlap(prepared, k=None, metric="overlap")
    if not scores or not all(math.isfinite(v) for v in scores.values()):
        raise ValueError("No comparable perturbations")
    return {"metric": "de_wilcoxon_overlap", "cell_eval2": cell_eval2.__version__,
            "input": "external DE tables, caller responsible for DE provenance",
            "mean": sum(scores.values())/len(scores), "per_target": scores}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", type=Path, required=True)
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = score_paired_de(args.real, args.pred)
    with args.out.open("x", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, allow_nan=False)

