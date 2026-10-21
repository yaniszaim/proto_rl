# I4 (A4) learning check: TD3 with prototype libraries, regime known

Temperature chosen on development worlds (K = 8): tau* = 0.25 (mean REC by tau: 0.1: +1.45%, 0.25: +1.29%, 0.5: +4.45%).

**Success criterion (plan A4):** K = 8 within 5% of the oracle in all four worlds -> **MET**; MLP within 3% -> **NOT MET**.

## REC vs the regime-known oracle (mean over 5 seeds; sd across seeds; worst seed)

| World | Actor | K | Mean REC | sd | Worst seed | Policy error vs oracle (r0 / r1) | Case-action error (r0 / r1) |
|---|---|---|---|---|---|---|---|
| AO-E | MLP | - | +2.33% | 0.76% | +3.31% | 0.035 / 0.040 | - |
| AO-E | prototype | 4 | +6.65% | 2.39% | +10.91% | 0.080 / 0.083 | 0.033 / 0.048 |
| AO-E | prototype | 8 | +1.27% | 0.27% | +1.47% | 0.045 / 0.034 | 0.106 / 0.093 |
| AO-E | prototype | 16 | +1.29% | 0.10% | +1.41% | 0.046 / 0.039 | 0.108 / 0.099 |
| AO-U | MLP | - | +6.31% | 3.97% | +13.04% | 0.113 / 0.031 | - |
| AO-U | prototype | 4 | +6.04% | 0.85% | +6.78% | 0.110 / 0.060 | 0.070 / 0.013 |
| AO-U | prototype | 8 | +2.23% | 0.60% | +3.22% | 0.067 / 0.033 | 0.156 / 0.087 |
| AO-U | prototype | 16 | +1.77% | 0.17% | +2.02% | 0.081 / 0.027 | 0.181 / 0.096 |
| AS-E | MLP | - | +2.33% | 0.84% | +3.03% | 0.020 / 0.013 | - |
| AS-E | prototype | 4 | +4.29% | 0.97% | +5.91% | 0.087 / 0.041 | 0.053 / 0.049 |
| AS-E | prototype | 8 | +1.39% | 0.93% | +3.01% | 0.021 / 0.028 | 0.035 / 0.077 |
| AS-E | prototype | 16 | +1.46% | 0.62% | +2.43% | 0.020 / 0.029 | 0.103 / 0.098 |
| AS-U | MLP | - | +2.22% | 0.59% | +2.93% | 0.069 / 0.013 | - |
| AS-U | prototype | 4 | +3.23% | 0.82% | +4.59% | 0.111 / 0.031 | 0.070 / 0.022 |
| AS-U | prototype | 8 | +2.45% | 1.19% | +3.84% | 0.048 / 0.022 | 0.089 / 0.105 |
| AS-U | prototype | 16 | +2.39% | 1.12% | +4.33% | 0.075 / 0.022 | 0.165 / 0.105 |

Policy error: mean absolute difference between the learned and the oracle action over x in [-1.5, 1.5]. Case-action error: the same at the case states only. The learned case actions need not equal the oracle's, because the action is a similarity-weighted blend of neighbouring cases.
