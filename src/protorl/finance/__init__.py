"""Stage D: regime-aware hedging built on the existing Deep Hedging / ProtoHedge code (~/deephedging).

Trades do not move prices here, so what is learned about the regime does not depend on the trades and SIW
reduces exactly to stakes weighting (Proposition P4); the stakes are k_i proportional to sigma_i^2.
"""
from .deephedging_bridge import deephedging_module, deephedging_modules
from .regime_world import RegimeVolConfig, RegimeVolWorld, bs_call_delta

__all__ = ["deephedging_module", "deephedging_modules", "RegimeVolConfig", "RegimeVolWorld", "bs_call_delta"]
