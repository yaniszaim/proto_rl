# X5: regime-aware ProtoHedge vs ProtoHedge, fresh seeds and paths, across vol-of-vol

| Pre-registered check | Pass | Detail |
|---|---|---|
| X5-1 SV (X2's world): regime-aware beats ProtoHedge, lower bound > 0 | ✓ | +6.38% [+5.38%, +7.34%] |
| X5-2 the gain grows with vol-of-vol: gain(1.0) - gain(0.25), lower bound > 0 | ✗ | +0.33% [-0.34%, +1.05%] |
| X5-3 Black-Scholes: non-inferior, lower bound > -1% | ✓ | -0.09% [-0.40%, +0.20%] |
| X5-4 beats ProtoHedge (lower bound > 0) in at least 3 of the 4 worlds | ✗ | SV_vv0.5 |

| World | Comparison (test CVaR5 change, + = less tail risk) | Change | 95% interval |
|---|---|---|---|
| BS | regime_stakes vs proto_single | -0.09% | [-0.40%, +0.20%] |
| BS | regime_stakes vs regime_avg | +0.27% | [+0.12%, +0.40%] |
| BS | regime_stakes vs dh_none | +0.02% | [-0.58%, +0.65%] |
| SV_vv0.25 | regime_stakes vs proto_single | -0.54% | [-0.78%, -0.30%] |
| SV_vv0.25 | regime_stakes vs regime_avg | +0.33% | [-0.17%, +0.85%] |
| SV_vv0.25 | regime_stakes vs dh_none | -7.89% | [-9.33%, -6.48%] |
| SV_vv0.5 | regime_stakes vs proto_single | +6.38% | [+5.38%, +7.34%] |
| SV_vv0.5 | regime_stakes vs regime_avg | +0.60% | [+0.32%, +0.87%] |
| SV_vv0.5 | regime_stakes vs dh_none | -3.86% | [-4.79%, -3.00%] |
| SV_vv1.0 | regime_stakes vs proto_single | -0.21% | [-0.84%, +0.46%] |
| SV_vv1.0 | regime_stakes vs regime_avg | +0.15% | [-1.66%, +1.97%] |
| SV_vv1.0 | regime_stakes vs dh_none | -14.10% | [-17.38%, -10.89%] |

| World | Agent | Mean | CVaR50 | CVaR5 | runs |
|---|---|---|---|---|---|
| BS | dh_none | -0.0359 | -0.0440 | -0.0605 | 3 |
| BS | proto_single | -0.0359 | -0.0432 | -0.0605 | 3 |
| BS | regime_avg | -0.0359 | -0.0432 | -0.0607 | 3 |
| BS | regime_stakes | -0.0359 | -0.0433 | -0.0605 | 3 |
| SV_vv0.25 | dh_none | -0.0469 | -0.0772 | -0.1572 | 3 |
| SV_vv0.25 | proto_single | -0.0469 | -0.0827 | -0.1687 | 3 |
| SV_vv0.25 | regime_avg | -0.0473 | -0.0829 | -0.1702 | 3 |
| SV_vv0.25 | regime_stakes | -0.0474 | -0.0825 | -0.1696 | 3 |
| SV_vv0.5 | dh_none | -0.0471 | -0.0763 | -0.1509 | 3 |
| SV_vv0.5 | proto_single | -0.0468 | -0.0821 | -0.1674 | 3 |
| SV_vv0.5 | regime_avg | -0.0469 | -0.0799 | -0.1576 | 3 |
| SV_vv0.5 | regime_stakes | -0.0466 | -0.0796 | -0.1567 | 3 |
| SV_vv1.0 | dh_none | -0.0445 | -0.0740 | -0.1533 | 3 |
| SV_vv1.0 | proto_single | -0.0469 | -0.0828 | -0.1745 | 3 |
| SV_vv1.0 | regime_avg | -0.0483 | -0.0843 | -0.1752 | 3 |
| SV_vv1.0 | regime_stakes | -0.0465 | -0.0810 | -0.1749 | 3 |

HMM volatilities (annualised): {'BS': '[0.193, 0.194]', 'SV_vv0.25': '[0.188, 0.205]', 'SV_vv0.5': '[0.184, 0.22]', 'SV_vv1.0': '[0.148, 0.315]'}
