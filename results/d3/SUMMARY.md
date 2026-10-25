# D3: regime-aware ProtoHedge on the real option panel (European calls, 10 underlyings, test 2022-2024)

**Gate (reproduces the study's single-library ProtoHedge):** PASS. **Pre-registered success:** non-inferior to single-library ProtoHedge and at least as good as Deep Hedging (with and without the belief) in test CVaR5 -> **NOT MET**.

| Check | Pass | Detail |
|---|---|---|
| gate_reproduces_study_proto | ✓ | validation CVaR5 of proto_single vs the study's saved models: mean relative difference +0.0% (allowed within 10%); by underlying AAPL -0.7%, IWM +1.8%, NVDA -6.3%, QQQ -1.2%, SPY +9.7%, TLT +0.1%, XLE -3.2%, XLF +6.6%, XLK -6.6%, XLV -0.1% |
| H1_noninferior_to_proto_single | ✗ | test CVaR5 change -3.8% [-8.4%, -0.2%] (non-inferior if the lower bound exceeds -5%) |
| H2_at_least_as_good_as_dh_none | ✓ | test CVaR5 change +7.9% [-7.4%, +18.6%] (pass if the estimate is >= 0) |
| H2_at_least_as_good_as_dh_belief | ✓ | test CVaR5 change +5.9% [-8.8%, +15.4%] (pass if the estimate is >= 0) |

Pooled relative change, candidate over baseline (mean over underlyings; CVaR averaged over seeds; 95% paired circular block bootstrap, block 20). Higher = less risk.

| Candidate | Baseline | Test CVaR5 | Test CVaR50 | Underlyings improved (CVaR5) |
|---|---|---|---|---|
| regime_stakes | proto_single | -3.8% [-8.4%, -0.2%] | -0.2% [-3.6%, +3.1%] | 3/10 |
| regime_stakes | dh_none | +7.9% [-7.4%, +18.6%] | +17.7% [-0.4%, +29.9%] | 7/10 |
| regime_stakes | dh_belief | +5.9% [-8.8%, +15.4%] | +13.4% [-3.8%, +25.6%] | 6/10 |
| regime_stakes | regime_avg | +1.1% [-1.2%, +2.7%] | +2.2% [+0.4%, +4.0%] | 8/10 |
| regime_stakes | proto_belief | -1.7% [-5.4%, +0.8%] | +0.2% [-2.2%, +2.4%] | 4/10 |
| dh_belief | dh_none | +2.1% [-1.7%, +6.1%] | +5.8% [+2.5%, +8.5%] | 6/10 |
| proto_belief | proto_single | -2.3% [-5.5%, +1.6%] | -0.4% [-5.0%, +4.4%] | 5/10 |
| proto_single | dh_none | +11.0% [-3.1%, +21.6%] | +17.1% [-3.0%, +30.8%] | 8/10 |
| regime_stakes | delta | -45.8% [-63.1%, -30.6%] | +4.6% [-2.2%, +10.5%] | 1/10 |
| proto_single | delta | -41.9% [-58.7%, -25.8%] | +3.7% [-4.5%, +10.4%] | 1/10 |
| regime_stakes [volatile_start] | proto_single | -1.1% [-4.3%, +2.3%] |  | 4/10 |
| regime_stakes [calm_start] | proto_single | -10.5% [-15.8%, -5.0%] |  | 3/10 |

Means over underlyings and seeds (liability offset in units of the initial spot; spot ratio = mean spot position / mean listed-call delta).

| Arm | Val CVaR5 | Test mean | Test CVaR50 | Test CVaR5 | Spot ratio calm / volatile (test) | |option| | At bound |
|---|---|---|---|---|---|---|---|
| regime_stakes | -0.1316 | -0.0216 | -0.0396 | -0.1055 | 0.69 / 0.82 | 0.151 | 0.05 |
| regime_avg | -0.1279 | -0.0226 | -0.0404 | -0.1064 | 0.66 / 0.79 | 0.157 | 0.03 |
| proto_single | -0.1337 | -0.0227 | -0.0402 | -0.1039 | 0.72 / 0.68 | 0.106 | 0.03 |
| proto_belief | -0.1290 | -0.0219 | -0.0396 | -0.1046 | 0.66 / 0.84 | 0.143 | 0.05 |
| dh_none | -0.1163 | -0.0237 | -0.0473 | -0.1146 | 1.46 / 1.77 | 0.370 | 0.58 |
| dh_belief | -0.1193 | -0.0239 | -0.0448 | -0.1091 | 1.18 / 1.60 | 0.515 | 0.68 |
| delta (analytic) | -0.0893 | -0.0303 | -0.0405 | -0.0705 | | | |
| unhedged (analytic) | -0.1623 | -0.0317 | -0.0617 | -0.1377 | | | |
