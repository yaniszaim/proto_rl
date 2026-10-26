# D2 (redesigned): cross-hedging under correlation-sign regimes (simulated)

3 seeds, 800 epochs, test paths 20000. Liability offset (higher is better); CVaR5 = mean of the worst 5% of test paths.
**Gate (learning check):** PASS. **Pre-registered success (plan D2):** less tail risk than single-library ProtoHedge and than averaging, and close to Deep Hedging given the belief -> **MET**.

| Check | Pass | Detail |
|---|---|---|
| gate_regime_oracle | ✓ | CVaR50 -0.0406 vs analytic oracle -0.0403 (allowed: within 5%) |
| gate_dh_regime | ✓ | CVaR50 -0.0406 vs analytic oracle -0.0403 (allowed: within 5%) |
| stakes_beats_proto_single | ✓ | CVaR5 difference +0.0175 [+0.0158, +0.0191] (higher = less tail risk) |
| stakes_beats_regime_avg | ✓ | CVaR5 difference +0.0019 [+0.0011, +0.0026] (higher = less tail risk) |
| close_to_dh_belief | ✓ | stakes -0.1069 vs Deep Hedging with belief -0.1048 (allowed: within 10%) |
| exploratory_stakes_vs_regime_map |  | -0.0001 [-0.0006, +0.0004] |
| exploratory_stakes_vs_proto_belief |  | -0.0007 [-0.0015, -0.0000] |
| exploratory_stakes_vs_regime_oracle |  | -0.0085 [-0.0094, -0.0075] |
| exploratory_stakes_vs_dh_regime |  | -0.0107 [-0.0120, -0.0094] |
| exploratory_stakes_vs_dh_none |  | +0.0179 [+0.0162, +0.0196] |


| Agent | Mean | CVaR50 (objective) | CVaR5 | CVaR5, calm start | CVaR5, stressed start | Parameters |
|---|---|---|---|---|---|---|
| regime_stakes | -0.0229 | -0.0420 | -0.1069 | -0.1047 | -0.1089 | 616 |
| regime_avg | -0.0229 | -0.0421 | -0.1088 | -0.1060 | -0.1113 | 616 |
| regime_map | -0.0229 | -0.0423 | -0.1068 | -0.1054 | -0.1080 | 616 |
| regime_oracle | -0.0229 | -0.0406 | -0.0985 | -0.0938 | -0.1026 | 616 |
| proto_single | -0.0227 | -0.0453 | -0.1244 | -0.1246 | -0.1242 | 324 |
| proto_belief | -0.0230 | -0.0421 | -0.1062 | -0.1022 | -0.1100 | 389 |
| dh_none | -0.0227 | -0.0453 | -0.1248 | -0.1245 | -0.1251 | 961 |
| dh_belief | -0.0229 | -0.0422 | -0.1048 | -0.1015 | -0.1078 | 981 |
| dh_regime | -0.0228 | -0.0406 | -0.0963 | -0.0903 | -0.1014 | 981 |
