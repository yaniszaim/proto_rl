"""Learning agents (PyTorch). Imported explicitly so the NumPy core does not depend on torch."""
from .td3 import TD3Config, TwinCritic, actor_policy, train_td3

__all__ = ["TD3Config", "TwinCritic", "actor_policy", "train_td3"]
