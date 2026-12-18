"""Shared, fixed input catalog. No arbitrary uploads or alternate panels."""
from pathlib import Path

from ..data import load_perturbation_data
from ..splits import make_target_splits

ROOT = Path(__file__).resolve().parents[3]
FILES = {"K562": "K562_essential_normalized_bulk_01.h5ad",
         "RPE1": "rpe1_normalized_bulk_01.h5ad"}


def list_datasets() -> list[str]:
    return list(FILES)


def load_dataset(line: str, root: Path = ROOT):
    if line not in FILES:
        raise ValueError(f"Unknown dataset {line!r}. Expected one of {list_datasets()}")
    return load_perturbation_data(str(Path(root) / "data" / FILES[line]), line,
                                  fixed_panel=True)


def development_indices(data):
    return make_target_splits(data.target_key)["dev_idx"]
