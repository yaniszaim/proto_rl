# X5: regime-aware ProtoHedge vs ProtoHedge, fresh seeds and paths, across vol-of-vol

| Pre-registered check | Pass | Detail |
|---|---|---|
| X5-1 SV (X2's world): regime-aware beats ProtoHedge, lower bound > 0 | ✓ | +6.38% [+5.38%, +7.34%] |

| World | Comparison (test CVaR5 change, + = less tail risk) | Change | 95% interval |
|---|---|---|---|
| SV_vv0.5 | regime_stakes vs proto_single | +6.38% | [+5.38%, +7.34%] |

| World | Agent | Mean | CVaR50 | CVaR5 | runs |
|---|---|---|---|---|---|
| SV_vv0.5 | proto_single | -0.0468 | -0.0821 | -0.1674 | 3 |
| SV_vv0.5 | regime_stakes | -0.0466 | -0.0796 | -0.1567 | 3 |

HMM volatilities (annualised): {'SV_vv0.5': '[0.184, 0.22]'}
