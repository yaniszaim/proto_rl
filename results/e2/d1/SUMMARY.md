# D1: inventory with demand regimes (ideal libraries), REC against the Bayes DP

**Pre-registered success (plan D1, SIW's regret form):** beats averaging and MAP and within 10% of Bayes in every world -> **MET**. **Scope prediction** (curvature stakes worse than averaging when shortages cost 9 times holding) -> **CONFIRMED**.

| Check | Pass | Detail |
|---|---|---|
| asymmetric_regret_beats_avg | ✓ | cost difference -2.03% [-2.19%, -1.87%] of avg's cost |
| asymmetric_regret_beats_map | ✓ | cost difference -4.20% [-4.46%, -3.95%] of map's cost |
| asymmetric_regret_within_10_of_bayes | ✓ | REC +0.03% |
| moderate_regret_beats_avg | ✓ | cost difference -0.48% [-0.53%, -0.43%] of avg's cost |
| moderate_regret_beats_map | ✓ | cost difference -1.97% [-2.11%, -1.83%] of map's cost |
| moderate_regret_within_10_of_bayes | ✓ | REC +0.05% |
| symmetric_regret_beats_avg | ✓ | cost difference -0.76% [-0.83%, -0.70%] of avg's cost |
| symmetric_regret_beats_map | ✓ | cost difference -2.66% [-2.80%, -2.52%] of map's cost |
| symmetric_regret_within_10_of_bayes | ✓ | REC -0.02% |
| asymmetric_curvature_stakes_worse_than_avg | ✓ | cost difference +4.58% [+4.42%, +4.75%] of averaging's cost (scope prediction) |
| exploratory_moderate_curvature_stakes_vs_avg |  | cost difference +1.54% [+1.43%, +1.64%] |
| exploratory_symmetric_curvature_stakes_vs_avg |  | cost difference -0.34% [-0.41%, -0.27%] |

| World | bayes | oracle | regret | stakes | avg | map |
|---|---|---|---|---|---|---|
| asymmetric | +0.00% | -23.52% | +0.03% | +6.78% | +2.10% | +4.42% |
| moderate | +0.00% | -18.11% | +0.05% | +2.08% | +0.54% | +2.06% |
| symmetric | +0.00% | -14.18% | -0.02% | +0.41% | +0.75% | +2.72% |
