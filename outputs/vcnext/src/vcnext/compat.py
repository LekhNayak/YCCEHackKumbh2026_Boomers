"""Read-only bridge to the teammate's `virtualcell` package.

Rationale: using their loader, splits and metrics verbatim means every number this
project reports is computed on *identical* partitions with *identical* metric code,
so a comparison against their Phase 2.6/2.7 results is a like-for-like comparison and
not an artefact of a reimplementation.  Nothing in their tree is ever written to.
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))            # vcnext/


def find_peer_root(start=ROOT, depth=6):
    """Locate the teammate's repository without assuming where this project sits.

    `PEER_ROOT` wins if it is set. Otherwise look for the directory holding
    `src/virtualcell`: first every ancestor of this project (which covers vcnext living
    *inside* that repository, e.g. under `outputs/`), then the children of each ancestor
    (which covers the two being siblings). Both layouts have been used, so neither is
    hard-coded.
    """
    env = os.environ.get("PEER_ROOT")
    if env:
        root = os.path.abspath(env)
        if not os.path.isdir(os.path.join(root, "src", "virtualcell")):
            raise RuntimeError(f"PEER_ROOT={root} has no src/virtualcell")
        return root

    def holds(d):
        return os.path.isdir(os.path.join(d, "src", "virtualcell"))

    here, seen = ROOT, []
    for _ in range(depth):
        seen.append(here)
        parent = os.path.dirname(here)
        if parent == here:
            break
        here = parent
    for d in seen:                                   # an ancestor of this project
        if holds(d):
            return d
    for d in seen:                                   # or a sibling at some level
        try:
            names = sorted(os.listdir(d))
        except OSError:
            continue
        for name in names:
            cand = os.path.join(d, name)
            if cand not in seen and os.path.isdir(cand) and holds(cand):
                return cand
    raise RuntimeError(
        "peer repository not found: no directory holding src/virtualcell above or beside "
        f"{ROOT}. Set PEER_ROOT to it.")


PEER_ROOT = find_peer_root()
PEER = os.path.join(PEER_ROOT, "src")
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "outputs")

if PEER not in sys.path:
    sys.path.insert(0, PEER)

PATHS = {
    "K562": os.path.join(DATA, "K562_essential_normalized_bulk_01.h5ad"),
    "RPE1": os.path.join(DATA, "rpe1_normalized_bulk_01.h5ad"),
}

from virtualcell import data as vdata          # noqa: E402
from virtualcell import splits as vsplits      # noqa: E402
from virtualcell import metrics as vmetrics    # noqa: E402
from virtualcell import baselines as vbaselines  # noqa: E402


def load(cell_line: str):
    return vdata.load_perturbation_data(PATHS[cell_line], cell_line)
