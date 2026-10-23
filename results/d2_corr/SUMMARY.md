# D2 (redesigned): cross-hedging under correlation-sign regimes (simulated)

3 seeds, 800 epochs, test paths 20000. Liability offset (higher is better); CVaR5 = mean of the worst 5% of test paths.
**Gate (learning check):** PASS. **Pre-registered success (plan D2):** less tail risk than single-library ProtoHedge and than averaging, and close to Deep Hedging given the belief -> **MET**.

| Check | Pass | Detail |
|---|---|---|
| gate_regime_oracle | ✓ | CVaR50 -0.0409 vs analytic oracle -0.0398 (allowed: within 5%) |
| gate_dh_regime | ✓ | CVaR50 -0.0399 vs analytic oracle -0.0398 (allowed: within 5%) |
| stakes_beats_proto_single | ✓ | CVaR5 difference +0.0084 [+0.0077, +0.0091] (higher = less tail risk) |
| stakes_beats_regime_avg | ✓ | CVaR5 difference +0.0001 [+0.0001, +0.0002] (higher = less tail risk) |
| close_to_dh_belief | ✓ | stakes -0.1111 vs Deep Hedging with belief -0.1119 (allowed: within 10%) |
| exploratory_stakes_vs_regime_map |  | -0.0000 [-0.0001, +0.0001] |
| exploratory_stakes_vs_proto_belief |  | -0.0023 [-0.0027, -0.0020] |
| exploratory_stakes_vs_regime_oracle |  | -0.0076 [-0.0085, -0.0066] |
| exploratory_stakes_vs_dh_regime |  | -0.0156 [-0.0167, -0.0144] |
| exploratory_stakes_vs_dh_none |  | +0.0089 [+0.0081, +0.0096] |


| Agent | Mean | CVaR50 (objective) | CVaR5 | CVaR5, calm start | CVaR5, stressed start | Parameters |
|---|---|---|---|---|---|---|
| regime_stakes | -0.0220 | -0.0425 | -0.1111 | -0.1111 | -0.1111 | 616 |
| regime_avg | -0.0220 | -0.0426 | -0.1112 | -0.1114 | -0.1110 | 616 |
| regime_map | -0.0220 | -0.0426 | -0.1111 | -0.1113 | -0.1108 | 616 |
| regime_oracle | -0.0223 | -0.0409 | -0.1035 | -0.0989 | -0.1078 | 616 |
| proto_single | -0.0219 | -0.0438 | -0.1195 | -0.1206 | -0.1184 | 324 |
| proto_belief | -0.0221 | -0.0421 | -0.1088 | -0.1084 | -0.1091 | 389 |
| dh_none | -0.0219 | -0.0439 | -0.1200 | -0.1201 | -0.1198 | 961 |
| dh_belief | -0.0221 | -0.0427 | -0.1119 | -0.1117 | -0.1121 | 981 |
| dh_regime | -0.0225 | -0.0399 | -0.0956 | -0.0898 | -0.1007 | 981 |
