# D3 calibration: volatility regimes and spot hedges of real options (train and validation only)

**Primary quantity** (European calls, CVaR50-fitted, MAP-conditioned vs blind scaled delta, validation CVaR5, mean over 10 underlyings): **V = -7.7% [-16.0%, -2.8%]**, 2/10 underlyings improved -> **small decision value** (rule: material if V >= +2% and the interval excludes 0).

Relative change of the candidate over its baseline on validation (2019-2021); higher = less risk. Pooled = mean over underlyings; 95% paired circular block bootstrap interval (block 20).

| Liability | Candidate | Baseline | CVaR5 change | CVaR50 change | Underlyings improved (CVaR5) |
|---|---|---|---|---|---|
| european_call | map_cvar50 | blind_cvar50 | -7.7% [-16.0%, -2.8%] | -5.5% [-9.3%, -2.0%] | 2/10 |
| european_call | avg_cvar50 | blind_cvar50 | -10.1% [-17.3%, -4.2%] | -5.1% [-8.7%, -1.6%] | 2/10 |
| european_call | stakes_cvar50 | blind_cvar50 | -9.1% [-16.5%, -3.8%] | -5.6% [-9.2%, -2.3%] | 2/10 |
| european_call | map_cvar05 | blind_cvar05 | -0.7% [-3.5%, +1.8%] | +0.1% [-2.0%, +2.3%] | 4/10 |
| european_call | stakes_cvar05 | blind_cvar05 | -1.6% [-3.8%, +0.7%] | -0.2% [-2.4%, +2.3%] | 3/10 |
| european_call | mv_map | mv_blind | -3.6% [-5.4%, -0.6%] | -0.6% [-2.3%, +1.1%] | 4/10 |
| european_call | ceiling_map_cvar50 | ceiling_blind_cvar50 | +2.5% [-1.1%, +6.3%] | +4.9% [+1.6%, +7.6%] | 5/10 |
| european_call | blind_cvar50 | delta | -10.7% [-16.4%, -5.4%] | -7.4% [-11.3%, -3.8%] | 1/10 |
| european_call | delta | unhedged | +42.5% [+35.4%, +51.8%] | +41.0% [+34.2%, +45.4%] | 10/10 |
| asian_call | map_cvar50 | blind_cvar50 | -6.5% [-9.4%, -1.9%] | -1.2% [-4.0%, +1.4%] | 2/10 |
| asian_call | avg_cvar50 | blind_cvar50 | -6.9% [-9.9%, -2.1%] | -0.7% [-3.4%, +1.9%] | 3/10 |
| asian_call | stakes_cvar50 | blind_cvar50 | -7.0% [-9.7%, -3.0%] | -1.5% [-4.2%, +1.1%] | 1/10 |
| asian_call | map_cvar05 | blind_cvar05 | +0.6% [-0.8%, +2.0%] | +1.2% [-0.0%, +2.3%] | 6/10 |
| asian_call | stakes_cvar05 | blind_cvar05 | +0.2% [-0.5%, +1.1%] | +1.0% [+0.2%, +1.8%] | 5/10 |
| asian_call | mv_map | mv_blind | +0.1% [-1.3%, +1.7%] | +1.5% [+0.5%, +2.6%] | 6/10 |
| asian_call | ceiling_map_cvar50 | ceiling_blind_cvar50 | -5.4% [-15.0%, +5.4%] | +5.2% [+0.5%, +10.3%] | 4/10 |
| asian_call | blind_cvar50 | delta | +1.2% [-14.0%, +8.5%] | +0.4% [-14.5%, +10.5%] | 5/10 |
| asian_call | delta | unhedged | +22.5% [+8.1%, +32.1%] | +22.0% [+7.9%, +31.1%] | 10/10 |

Fitted hedge ratios (CVaR50 fit on 2005-2018 episodes): blind beta; MAP betas calm / volatile.

| Underlying | Liability | Blind | Calm | Volatile | Stakes ratio k_vol/k_calm |
|---|---|---|---|---|---|
| AAPL | european_call | 1.125 | 1.125 | 1.025 | 5.9 |
| AAPL | asian_call | 0.525 | 0.550 | 0.425 | 5.9 |
| IWM | european_call | 0.900 | 0.925 | 0.675 | 6.6 |
| IWM | asian_call | 0.400 | 0.425 | 0.275 | 6.6 |
| NVDA | european_call | 1.200 | 1.125 | 0.675 | 6.6 |
| NVDA | asian_call | 0.450 | 0.550 | 0.200 | 6.6 |
| QQQ | european_call | 0.950 | 0.975 | 0.575 | 6.2 |
| QQQ | asian_call | 0.450 | 0.525 | 0.250 | 6.2 |
| SPY | european_call | 0.825 | 0.900 | 0.500 | 9.9 |
| SPY | asian_call | 0.375 | 0.450 | 0.200 | 9.9 |
| TLT | european_call | 0.750 | 0.875 | 0.575 | 3.5 |
| TLT | asian_call | 0.275 | 0.325 | 0.225 | 3.5 |
| XLE | european_call | 0.625 | 0.725 | 0.375 | 6.5 |
| XLE | asian_call | 0.200 | 0.250 | 0.125 | 6.5 |
| XLF | european_call | 0.375 | 0.525 | 0.150 | 17.5 |
| XLF | asian_call | 0.125 | 0.200 | 0.050 | 17.5 |
| XLK | european_call | 0.700 | 0.850 | 0.350 | 7.4 |
| XLK | asian_call | 0.275 | 0.350 | 0.100 | 7.4 |
| XLV | european_call | 0.825 | 0.925 | 0.400 | 6.1 |
| XLV | asian_call | 0.325 | 0.425 | 0.125 | 6.1 |

Accounting check: the delta hedge reproduces the study's validation mean offset to within 4.9e-10 on every underlying and liability (accounting_check.csv).
