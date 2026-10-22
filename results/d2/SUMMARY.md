# D2: hedging under volatility regimes (simulated)

3 seeds, 400 epochs, test paths 20000. Liability offset (higher is better); CVaR5 = mean of the worst 5% of test paths.
**Pre-registered success (plan D2):** less tail risk than single-library ProtoHedge and than averaging, and close to Deep Hedging given the belief -> **NOT MET**.

| Check | Pass | Detail |
|---|---|---|
| stakes_beats_proto_single | ✗ | CVaR5 difference -0.0065 [-0.0070, -0.0060] (higher = less tail risk) |
| stakes_beats_regime_avg | ✗ | CVaR5 difference -0.0004 [-0.0008, -0.0001] (higher = less tail risk) |
| close_to_dh_belief | ✗ | stakes -0.0731 vs Deep Hedging with belief -0.0627 (allowed: within 10%) |
| exploratory_stakes_vs_regime_map |  | -0.0030 [-0.0033, -0.0026] |
| exploratory_stakes_vs_proto_belief |  | +0.0034 [+0.0029, +0.0040] |
| exploratory_stakes_vs_regime_oracle |  | +0.0033 [+0.0025, +0.0040] |
| exploratory_stakes_vs_dh_regime |  | -0.0131 [-0.0147, -0.0115] |
| exploratory_stakes_vs_dh_none |  | -0.0155 [-0.0172, -0.0139] |


| Agent | Mean | CVaR5 | CVaR5, calm start | CVaR5, volatile start | Parameters |
|---|---|---|---|---|---|
| regime_stakes | -0.0289 | -0.0731 | -0.0493 | -0.0845 | 470 |
| regime_avg | -0.0289 | -0.0727 | -0.0493 | -0.0835 | 470 |
| regime_map | -0.0289 | -0.0702 | -0.0486 | -0.0806 | 470 |
| regime_oracle | -0.0290 | -0.0764 | -0.0495 | -0.0914 | 470 |
| proto_single | -0.0289 | -0.0666 | -0.0474 | -0.0760 | 243 |
| proto_belief | -0.0289 | -0.0765 | -0.0492 | -0.0904 | 308 |
| dh_none | -0.0289 | -0.0577 | -0.0458 | -0.0615 | 941 |
| dh_belief | -0.0289 | -0.0627 | -0.0491 | -0.0667 | 961 |
| dh_regime | -0.0289 | -0.0601 | -0.0481 | -0.0639 | 961 |
