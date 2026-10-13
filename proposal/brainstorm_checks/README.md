# Exploratory checks behind FUTURE_DIRECTIONS.md

These scripts are quick numerical checks made while brainstorming (October 2026). They are not part of the preregistered protocol in `EXPERIMENT_PLAN.md`: they use direct policy search and dynamic programming instead of TD3, stationary policies, and a single fixed set of seeds. Treat the numbers as mechanism evidence and best-case bounds on each policy class, not as confirmation results.

All scripts use the E1 switching-actuator task exactly as specified in `EXPERIMENT_PLAN.md` (A = 0.92, cost x_{t+1}^2 + 0.05 a_t^2, a in [-1, 1], T = [[.98,.02],[.02,.98]], H = 200, gamma = 0.99, x0 ~ U[-1, 1], b0 = (1/2, 1/2)) and report discounted cost (lower is better). They need only NumPy and SciPy.

| Script | What it computes | Runtime (M-series laptop) |
|---|---|---|
| `mode_observed_dp.py` | Exact mode-observed (oracle) optimum with action bounds via a 2-D DP, compared with the clipped coupled-Riccati controller | ~1 min |
| `ambiguity_trap.py` | Fixed regime-optimal banks combined by posterior averaging, stakes weighting, QMDP, MAP, Thompson and a crude probe, under the exact filter; with `--dp`, a belief-grid DP gives the hidden-mode Bayes reference | ~4 min with `--dp` |
| `best_belief_linear.py` | Best policy in the posterior-averaging class with freely optimized (3-parameter) banks, and the same for MAP routing (Nelder–Mead, common random numbers) | ~10 min |
| `perturbed_start.py` | E1-S robustness to the initial belief: the exact "no control" equivalence holds only from b0 = (1/2, 1/2); perturbed starts still cost ~2x Bayes | ~1 min |
| `prototype_cem.py` | Best achievable prototype actors at equal total K = 18 (reference actions optimized by CEM): posterior-averaged banks, MAP-routed banks, belief-space prototypes | ~5 min |

Reproduce from the repository root:

```sh
cd proposal/brainstorm_checks
python mode_observed_dp.py
python ambiguity_trap.py E1-S E1-A E1-M --dp
python perturbed_start.py
python best_belief_linear.py E1-S E1-A
python prototype_cem.py E1-S E1-A
```

Saved outputs: `*_output.txt`.
