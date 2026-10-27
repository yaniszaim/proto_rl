"""Stage E2 (confirmation on fresh seeds): one switch for a fresh evaluation tape and a separate results tree.

Experiment scripts read the shared evaluation tape's seed and the results they depend on through these helpers. The
defaults reproduce the development runs exactly. The E2 driver (scripts/run_e2_confirmation.py) sets
PROTORL_EVAL_SEED and PROTORL_RESULTS; in that mode, choices tuned during development (information weights, network
settings, the weight cap) are read from the development results instead of being re-tuned.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def eval_seed(default: int = 10_001) -> int:
    """Seed of the shared evaluation tape."""
    return int(os.environ.get("PROTORL_EVAL_SEED", default))


def results_root() -> Path:
    """Where experiments write and read each other's results."""
    return Path(os.environ.get("PROTORL_RESULTS", ROOT / "results"))


def development_results() -> Path:
    """The development results, where frozen choices live."""
    return ROOT / "results"


def confirmation() -> bool:
    """True inside an E2 confirmation run."""
    return "PROTORL_RESULTS" in os.environ


def protocol_path(default: str, env: str = "PROTORL_X3_PROTOCOL") -> Path:
    """Protocol file for a script family; an environment variable points confirmation runs (e.g. A5) at their copy."""
    return Path(os.environ.get(env, ROOT / "configs" / default))
