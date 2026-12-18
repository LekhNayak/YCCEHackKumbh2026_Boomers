"""Serve the peer dashboard with this project's model selectable in it.

The peer repository ships a React dashboard over a FastAPI adapter
(`backend/app.py`), whose model list comes from `virtualcell.inference.ModelRegistry`.
Adding a model there would mean editing `registry.py`, whose `build()` closure ends in
`raise ValueError(f"Unknown adapter kind {kind!r}")`.  **This project does not write to that
repository.**  So the two things that have to change are changed in THIS process, at import
time, and nothing on their disk is touched:

  1. `virtualcell.services.datasets.load_dataset` is rebound to read the archives from this
     project's `data/` directory.  Their `data/` is empty here (the `.h5ad` files are
     git-ignored), and copying files into their working tree -- even ignored ones -- is
     exactly the kind of change this project avoids.  Their function already takes a `root`
     argument, so this is their own supported parameter, not a reach into internals.

  2. `ModelRegistry` is SUBCLASSED, not patched: `VcnextRegistry.load` intercepts the single
     name `vcnext` and returns the adapter `vcnext.serve` already builds, and
     `list_models` appends one entry so the browser's model picker offers it.  Every other
     name falls through to `super()` unchanged, so their models behave exactly as before.
     `serve.build_vcnext_model` already returns a real `PredictorAdapter` -- the peer
     engine's own documented wrapper -- which is why no adapter kind is needed at all.

Both patches are applied BEFORE `backend.app` is imported, because their modules use
`from ... import name`, which copies the reference.

Run it:

    cd <peer repo>
    PYTHONPATH=<this repo>/src python -m uvicorn vcnext.integration.peer_app:app --port 8000

then the peer frontend on 5173 as their `docs/DASHBOARD_APP.md` describes.

CAVEAT, stated because the dashboard will show it: their `phase30` checkpoints are
`locked.json` + `manifest.json` only -- `model.pt` is git-ignored and absent here -- so
`phase30` and anything mixing it cannot load in this checkout.  `phase26`, `mean`, `ridge`
and `vcnext` fit from the data and do work.  That is a property of the checkout, not a defect
in their code, and no number from a failed load is reported anywhere.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

VCNEXT_ROOT = Path(__file__).resolve().parents[3]          # .../vcnext
DATA_ROOT = Path(os.environ.get("VCNEXT_DATA_ROOT", VCNEXT_ROOT))
# Found, not assumed: this project has lived both beside the peer repository and inside it.
sys.path.insert(0, str(VCNEXT_ROOT / "src"))
from vcnext.compat import find_peer_root                   # noqa: E402
PEER_ROOT = Path(find_peer_root())


def _prepare():
    if not (PEER_ROOT / "backend" / "app.py").is_file():
        raise RuntimeError(
            f"peer dashboard not found under {PEER_ROOT}. Set PEER_ROOT to the repository "
            f"that contains backend/app.py.")
    if not (DATA_ROOT / "data").is_dir():
        raise RuntimeError(f"no data/ directory under {DATA_ROOT}; set VCNEXT_DATA_ROOT.")
    for p in (str(PEER_ROOT), str(PEER_ROOT / "src"), str(VCNEXT_ROOT / "src")):
        if p not in sys.path:
            sys.path.insert(0, p)

    # ---- 1. data root -------------------------------------------------------------
    from virtualcell.services import datasets as _datasets
    _inner = _datasets.load_dataset

    def load_dataset(line: str, root=None):
        # The `root` argument is DELIBERATELY ignored. Their services call this as
        # `load_dataset(line, root=self.root)` with the repository root, and that same root
        # must keep pointing at their tree for `configs/inference.json` and
        # `checkpoints/`. Only the `.h5ad` archives move, so only this call is redirected.
        return _inner(line, DATA_ROOT)

    load_dataset.__doc__ = (_inner.__doc__ or "") + \
        f"\n\nRebound by vcnext.integration.peer_app to read from {DATA_ROOT}."
    _datasets.load_dataset = load_dataset

    # ---- 2. the model registry ----------------------------------------------------
    from virtualcell.inference.registry import ModelRegistry
    from virtualcell.inference.registry import panel_digest
    from vcnext.serve import build_vcnext_model, VERSION, GAIN

    class VcnextRegistry(ModelRegistry):
        """The peer registry, plus the single extra model name `vcnext`."""

        NAME = "vcnext"

        def list_models(self, line):
            models = super().list_models(line)
            if line in GAIN:
                models.append({"name": self.NAME, "cell_line": line, "kind": "vcnext",
                               "version": VERSION})
            return models

        def load(self, name: str, data, weights: dict | None = None):
            if name != self.NAME:
                return super().load(name, data, weights)
            if weights is not None:
                raise ValueError("Weights are only accepted for configurable ensembles")
            # The same two guards their own `load` applies, repeated rather than skipped:
            # a model must refuse a panel it was not fitted against.
            manifest = self.config["panels"].get(data.cell_line)
            if not manifest or manifest["fingerprint"] != data.fingerprint:
                raise ValueError("Incompatible cell line or dataset fingerprint")
            if manifest["order_sha256"] != panel_digest(data):
                raise ValueError("Target or feature order mismatch")
            adapter, _ctx = build_vcnext_model(data.cell_line)
            return adapter

    from virtualcell.services import prediction_service as _ps
    _ps.ModelRegistry = VcnextRegistry

    # ---- 3. the HTTP adapter's file preconditions ---------------------------------
    # `backend.adapter.require` resolves `data/` against THEIR repository root, and its
    # caller asks for a phase30 checkpoint for every model outside a hard-coded
    # `("mean", "ridge")` allowlist -- so `vcnext` was refused for a checkpoint it does not
    # use. Both are rebound here. `backend.app` holds the module (`from . import adapter as
    # A`) and calls `A.load_model(...)`, so attribute patches take effect; their own logic is
    # delegated to rather than reimplemented.
    import threading
    from backend import adapter as _ad

    _tl = threading.local()
    NO_CHECKPOINT = {"mean", "ridge", VcnextRegistry.NAME}
    _orig_require, _orig_load_model = _ad.require, _ad.load_model

    def require(line, checkpoint=False):
        if line not in _ad.FILES:
            raise ValueError(f"Unknown dataset: {line}")
        if getattr(_tl, "no_checkpoint", False):
            checkpoint = False
        missing = []
        if not (DATA_ROOT / "data" / _ad.FILES[line]).exists():
            missing.append(f"data/{_ad.FILES[line]}")
        if checkpoint and not (
                _ad.ROOT / "checkpoints" / "phase30" / line / "model.pt").exists():
            missing.append(f"checkpoints/phase30/{line}/model.pt")
        if missing:
            raise _ad.Unavailable(
                f"Required files are missing for {line}: {', '.join(missing)}", missing)

    def availability():
        data = {k: (DATA_ROOT / "data" / f).exists() for k, f in _ad.FILES.items()}
        ckpt = {k: (_ad.ROOT / "checkpoints" / "phase30" / k / "model.pt").exists()
                for k in _ad.FILES}
        return data, ckpt

    def load_model(s, line, name):
        _tl.no_checkpoint = name in NO_CHECKPOINT
        try:
            return _orig_load_model(s, line, name)
        finally:
            _tl.no_checkpoint = False

    _ad.require, _ad.availability, _ad.load_model = require, availability, load_model
    try:
        from virtualcell.services import simulation_service as _ss
        if getattr(_ss, "ModelRegistry", None) is not None:
            _ss.ModelRegistry = VcnextRegistry
    except Exception:
        pass
    return VcnextRegistry


REGISTRY = _prepare()

from backend.app import app                                  # noqa: E402,F401
