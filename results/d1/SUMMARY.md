# D1: inventory with demand regimes (ideal libraries), REC against the Bayes DP

**Pre-registered success (plan D1, SIW's regret form):** beats averaging and MAP and within 10% of Bayes in every world -> **MET**. **Scope prediction** (curvature stakes worse than averaging when shortages cost 9 times holding) -> **CONFIRMED**.

| Check | Pass | Detail |
|---|---|---|
| asymmetric_regret_beats_avg | ✓ | cost difference -1.99% [-2.15%, -1.83%] of avg's cost |
| asymmetric_regret_beats_map | ✓ | cost difference -4.00% [-4.26%, -3.74%] of map's cost |
| asymmetric_regret_within_10_of_bayes | ✓ | REC +0.06% |
| moderate_regret_beats_avg | ✓ | cost difference -0.49% [-0.54%, -0.43%] of avg's cost |
| moderate_regret_beats_map | ✓ | cost difference -1.85% [-1.99%, -1.71%] of map's cost |
| moderate_regret_within_10_of_bayes | ✓ | REC +0.05% |
| symmetric_regret_beats_avg | ✓ | cost difference -0.79% [-0.85%, -0.72%] of avg's cost |
| symmetric_regret_beats_map | ✓ | cost difference -2.55% [-2.68%, -2.41%] of map's cost |
| symmetric_regret_within_10_of_bayes | ✓ | REC -0.01% |
| asymmetric_curvature_stakes_worse_than_avg | ✓ | cost difference +4.60% [+4.44%, +4.77%] of averaging's cost (scope prediction) |
| exploratory_moderate_curvature_stakes_vs_avg |  | cost difference +1.56% [+1.46%, +1.66%] |
| exploratory_symmetric_curvature_stakes_vs_avg |  | cost difference -0.36% [-0.43%, -0.29%] |

| World | bayes | oracle | regret | stakes | avg | map |
|---|---|---|---|---|---|---|
| asymmetric | +0.00% | -23.40% | +0.06% | +6.78% | +2.08% | +4.23% |
| moderate | +0.00% | -18.08% | +0.05% | +2.11% | +0.54% | +1.93% |
| symmetric | +0.00% | -14.16% | -0.01% | +0.43% | +0.79% | +2.61% |
