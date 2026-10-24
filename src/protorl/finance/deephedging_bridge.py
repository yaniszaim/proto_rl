"""Import the existing Deep Hedging / ProtoHedge code without copying it into this repository.

The code lives in a folder named `deephedging` whose modules import each other as `deephedging.*`, so its
parent folder must be importable. The location defaults to ~/deephedging and can be overridden with the
environment variable PROTORL_DEEPHEDGING_PATH. The parent is appended (not prepended) to sys.path, so it
never shadows installed packages.
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path


def deephedging_module(name: str):
    """Import one module of the Deep Hedging code, e.g. 'world_real_torch'."""
    deephedging_modules()
    return importlib.import_module(f"deephedging.{name}")


def deephedging_modules():
    """Return (agents_torch, gym_torch, objectives_torch, trainer_torch, base_torch)."""
    root = Path(os.environ.get("PROTORL_DEEPHEDGING_PATH", Path.home() / "deephedging")).expanduser().resolve()
    if not (root / "agents_torch.py").exists():
        raise ImportError(f"Deep Hedging code not found at {root} (set PROTORL_DEEPHEDGING_PATH)")
    if root.name != "deephedging":
        raise ImportError(f"the Deep Hedging folder must be named 'deephedging' (found {root.name})")
    parent = str(root.parent)
    if parent not in sys.path:
        sys.path.append(parent)
    names = ["agents_torch", "gym_torch", "objectives_torch", "trainer_torch", "base_torch"]
    return tuple(importlib.import_module(f"deephedging.{n}") for n in names)
