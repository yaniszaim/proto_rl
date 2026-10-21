"""Regime-aware prototype policies: interpretable RL under hidden regimes.

Subpackages
-----------
envs        simulated environments with hidden regimes (switching linear-quadratic cells)
filters     the regime tracker: exact HMM filter producing the belief b_t
references  answer keys: regime-known oracle (Riccati, constrained DP), Bayes-optimal belief DP, one-step E0
actors      prototype libraries and combination rules (averaging, stakes, QMDP, MAP, Thompson, SIW)
eval        scenario tapes, rollouts, metrics
utils       I/O and run manifests
"""

__version__ = "0.1.0"
