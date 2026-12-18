"""Run panel-index inference or compare a frozen model on the Stage 1 dev panel."""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "POLARS_MAX_THREADS"):
    os.environ[key] = "1"

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from virtualcell.services.prediction_service import PredictionService


def main():
    p = argparse.ArgumentParser(description=__doc__)
    service = PredictionService()
    p.add_argument("--line", choices=service.list_datasets(), required=True)
    p.add_argument("--model", default="phase30")
    p.add_argument("--weights", type=json.loads, help="JSON model weights for --model ensemble")
    choice = p.add_mutually_exclusive_group()
    choice.add_argument("--indices", nargs="+", type=int, help="Default first two dev rows")
    choice.add_argument("--evaluate", action="store_true")
    p.add_argument("--output", type=Path, help="New JSON file for full output")
    args = p.parse_args()
    if args.output and args.output.exists():
        p.error(f"File already exists: {args.output}")
    service.load_model(args.line, args.model, args.weights)
    if args.evaluate:
        result = summary = service.evaluate_development()
    else:
        result = service.get_uncertainty(args.indices or service.development_indices()[:2])
        summary = {k: v for k, v in result.items() if k not in ("delta", "feature_order")}
        summary.update(model=args.model, n_features=len(result["feature_order"]))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(result, f, allow_nan=False)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
