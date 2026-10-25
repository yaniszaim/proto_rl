# X2: regime-aware ProtoHedge on ProtoHedge's simulated benchmarks (Black-Scholes, stochastic volatility)

**Pre-registered (no cost where regimes are only an approximation):** regime-aware ProtoHedge non-inferior to single-library ProtoHedge in both worlds -> **MET**.

| Check | Pass | Detail |
|---|---|---|
| BS_noninferior_to_proto_single | ✓ | CVaR5 change +0.9% [+0.6%, +1.1%] (non-inferior if above -5%) |
| exploratory_BS_stakes_vs_regime_avg |  | +0.3% [+0.2%, +0.4%] |
| exploratory_BS_stakes_vs_proto_belief |  | +0.5% [+0.4%, +0.7%] |
| exploratory_BS_stakes_vs_dh_none |  | +3.1% [+2.5%, +3.8%] |
| exploratory_BS_stakes_vs_dh_belief |  | +1.7% [+1.1%, +2.3%] |
| exploratory_BS_dh_belief_vs_dh_none |  | +1.5% [+1.1%, +1.8%] |
| SV_noninferior_to_proto_single | ✓ | CVaR5 change +3.7% [+2.9%, +4.5%] (non-inferior if above -5%) |
| exploratory_SV_stakes_vs_regime_avg |  | +2.3% [+2.0%, +2.6%] |
| exploratory_SV_stakes_vs_proto_belief |  | +2.7% [+1.8%, +3.7%] |
| exploratory_SV_stakes_vs_dh_none |  | -3.8% [-4.7%, -2.7%] |
| exploratory_SV_stakes_vs_dh_belief |  | -0.3% [-1.1%, +0.5%] |
| exploratory_SV_dh_belief_vs_dh_none |  | -3.4% [-4.0%, -2.8%] |

HMM volatilities (annualised) by world: {'BS': '[0.194, 0.195]', 'SV': '[0.187, 0.222]'}

| World | Agent | Mean | CVaR50 | CVaR5 |
|---|---|---|---|---|
| BS | dh_belief | -0.0360 | -0.0442 | -0.0608 |
| BS | dh_none | -0.0360 | -0.0440 | -0.0617 |
| BS | proto_belief | -0.0359 | -0.0432 | -0.0601 |
| BS | proto_single | -0.0359 | -0.0432 | -0.0603 |
| BS | regime_avg | -0.0359 | -0.0432 | -0.0600 |
| BS | regime_stakes | -0.0359 | -0.0431 | -0.0598 |
| SV | dh_belief | -0.0472 | -0.0765 | -0.1594 |
| SV | dh_none | -0.0472 | -0.0769 | -0.1541 |
| SV | proto_belief | -0.0478 | -0.0832 | -0.1644 |
| SV | proto_single | -0.0474 | -0.0835 | -0.1660 |
| SV | regime_avg | -0.0474 | -0.0806 | -0.1637 |
| SV | regime_stakes | -0.0474 | -0.0805 | -0.1599 |
