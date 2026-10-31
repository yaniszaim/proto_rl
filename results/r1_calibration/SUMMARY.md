# R1 calibration: smile-dynamics regimes and minimum-variance spot hedges of real options (train 2005-2018, validation 2019-2021)

**Primary quantity** V_S (European calls; minimum-variance hedge with smile-dynamics regimes and SIW's stakes weights vs the regime-blind minimum-variance hedge; validation CVaR5; mean over 10 underlyings): **-2.1% [-7.3%, +1.4%]**, 3/10 improved -> **small**.

Volatility regimes, same hedge and rule: V_V = -5.0% [-7.4%, -1.9%], 1/10 -> small. Rule: material if V >= +2% and the interval excludes 0. Selected for the learning comparison: **none**.

Relative change of the candidate over its baseline on validation; higher = less risk (std: relative reduction). Pooled = mean over underlyings; 95% paired circular block bootstrap interval (block 20).

| Liability | Candidate | Baseline | CVaR5 | CVaR50 | Std | Improved (CVaR5) |
|---|---|---|---|---|---|---|
| european_call | mv_S_stakes | mv_blind | -2.1% [-7.3%, +1.4%] | -0.4% [-2.3%, +1.6%] | -3.0% [-7.2%, +1.1%] | 3/10 |
| european_call | mv_S_avg | mv_blind | -1.9% [-8.2%, +2.5%] | -0.0% [-2.2%, +2.2%] | -2.9% [-8.0%, +2.4%] | 5/10 |
| european_call | mv_S_map | mv_blind | -2.6% [-9.3%, +2.1%] | -0.6% [-3.0%, +1.5%] | -3.6% [-8.7%, +2.2%] | 7/10 |
| european_call | mv_S_stakes | mv_S_avg | -0.4% [-1.6%, +0.8%] | -0.4% [-1.1%, +0.3%] | -0.4% [-1.8%, +0.6%] | 4/10 |
| european_call | mv_V_stakes | mv_blind | -5.0% [-7.4%, -1.9%] | -1.3% [-2.8%, +0.2%] | -5.0% [-7.3%, -1.7%] | 1/10 |
| european_call | mv_V_avg | mv_blind | -4.1% [-6.4%, -1.5%] | -0.2% [-1.5%, +1.2%] | -3.7% [-5.8%, -0.4%] | 1/10 |
| european_call | mv_V_map | mv_blind | -3.6% [-6.2%, -1.0%] | -0.3% [-1.7%, +1.3%] | -3.3% [-5.6%, -0.2%] | 1/10 |
| european_call | mv_V_stakes | mv_V_avg | -0.9% [-1.9%, +0.0%] | -1.1% [-1.6%, -0.6%] | -1.2% [-2.6%, -0.2%] | 3/10 |
| european_call | hw_S_stakes | hw_blind | -0.9% [-1.4%, -0.1%] | -0.2% [-0.5%, +0.1%] | -1.0% [-1.5%, -0.2%] | 3/10 |
| european_call | hw_V_stakes | hw_blind | -0.5% [-0.8%, +0.1%] | -0.1% [-0.4%, +0.1%] | -0.5% [-0.8%, +0.1%] | 3/10 |
| european_call | mv_blind | delta | +4.9% [+0.3%, +7.5%] | +1.1% [-1.4%, +3.1%] | -0.2% [-9.8%, +3.1%] | 7/10 |
| european_call | hw_blind | delta | -3.5% [-7.4%, -0.7%] | -4.3% [-6.2%, -2.2%] | -3.9% [-8.9%, -0.6%] | 1/10 |
| european_call | mv_blind | hw_blind | +8.1% [+5.9%, +9.4%] | +5.1% [+3.2%, +6.8%] | +3.6% [-2.5%, +5.2%] | 8/10 |
| european_call | mv_blind | mv_lin | -5.1% [-6.8%, -0.2%] | -4.0% [-5.4%, -2.7%] | -2.0% [-4.4%, +2.0%] | 1/10 |
| european_call | mv_lin | delta | +9.4% [+1.9%, +11.8%] | +4.8% [+1.4%, +7.7%] | +1.8% [-11.6%, +6.0%] | 8/10 |
| european_call | delta | unhedged | +42.5% [+35.8%, +51.6%] | +41.0% [+33.9%, +45.4%] | +57.5% [+50.7%, +66.7%] | 10/10 |
| asian_call | mv_S_stakes | mv_blind | -0.7% [-3.9%, +2.4%] | +0.3% [-1.2%, +1.9%] | -1.0% [-3.3%, +1.8%] | 5/10 |
| asian_call | mv_S_avg | mv_blind | +0.1% [-3.3%, +3.2%] | +0.7% [-0.9%, +2.4%] | -0.7% [-3.1%, +2.1%] | 5/10 |
| asian_call | mv_S_map | mv_blind | -0.3% [-3.7%, +2.9%] | +0.3% [-1.3%, +1.9%] | -0.7% [-3.2%, +2.4%] | 7/10 |
| asian_call | mv_S_stakes | mv_S_avg | -0.7% [-1.1%, -0.2%] | -0.4% [-0.8%, +0.0%] | -0.3% [-0.7%, -0.0%] | 2/10 |
| asian_call | mv_V_stakes | mv_blind | -0.2% [-1.6%, +1.5%] | +0.4% [-0.4%, +1.1%] | -0.3% [-1.3%, +0.9%] | 6/10 |
| asian_call | mv_V_avg | mv_blind | +0.7% [-1.2%, +2.6%] | +1.0% [+0.3%, +1.7%] | +0.2% [-0.9%, +1.5%] | 5/10 |
| asian_call | mv_V_map | mv_blind | +1.0% [-0.5%, +2.5%] | +1.1% [+0.5%, +1.8%] | +0.4% [-0.5%, +1.4%] | 7/10 |
| asian_call | mv_V_stakes | mv_V_avg | -0.9% [-1.3%, -0.4%] | -0.7% [-0.9%, -0.4%] | -0.5% [-0.8%, -0.3%] | 3/10 |
| asian_call | hw_S_stakes | hw_blind | -0.1% [-0.6%, +0.5%] | -0.1% [-0.4%, +0.3%] | +0.1% [-0.2%, +0.4%] | 7/10 |
| asian_call | hw_V_stakes | hw_blind | +0.1% [-0.3%, +0.4%] | -0.4% [-0.7%, -0.1%] | -0.2% [-0.6%, +0.1%] | 4/10 |
| asian_call | mv_blind | delta | +3.1% [-10.3%, +11.1%] | +4.0% [-8.9%, +11.6%] | +24.3% [+15.7%, +31.0%] | 6/10 |
| asian_call | hw_blind | delta | +2.4% [-0.8%, +4.3%] | +0.9% [-2.2%, +3.0%] | +6.8% [+5.4%, +8.0%] | 8/10 |
| asian_call | mv_blind | hw_blind | +0.9% [-9.9%, +7.9%] | +3.1% [-6.4%, +9.3%] | +18.7% [+10.4%, +25.3%] | 5/10 |
| asian_call | mv_blind | mv_lin | -29.0% [-41.9%, -23.3%] | -22.5% [-28.0%, -17.9%] | -43.5% [-59.0%, -36.5%] | 1/10 |
| asian_call | mv_lin | delta | +24.0% [+16.6%, +30.4%] | +21.2% [+10.5%, +27.6%] | +46.4% [+39.6%, +53.8%] | 10/10 |
| asian_call | delta | unhedged | +22.5% [+7.6%, +32.1%] | +22.0% [+7.3%, +31.9%] | +4.8% [-7.5%, +13.3%] | 10/10 |

Regime models (fitted on 2005-2018):

| Underlying | S slope low / high | S noise low / high | S stay low / high | S stakes ratio | S high days train / val | V stakes ratio | corr(S, V beliefs), val |
|---|---|---|---|---|---|---|---|
| AAPL | -0.118 / -0.149 | 0.0143 / 0.0625 | 0.925 / 0.639 | 3.8 | 12% / 11% | 5.9 | +0.47 |
| IWM | -0.083 / -0.143 | 0.0090 / 0.0318 | 0.971 / 0.832 | 3.5 | 11% / 19% | 6.6 | +0.60 |
| NVDA | -0.071 / -0.084 | 0.0188 / 0.1034 | 0.933 / 0.630 | 4.5 | 11% / 10% | 6.6 | +0.47 |
| QQQ | -0.102 / -0.171 | 0.0080 / 0.0244 | 0.964 / 0.863 | 3.1 | 17% / 23% | 6.2 | +0.61 |
| SPY | -0.116 / -0.185 | 0.0068 / 0.0255 | 0.974 / 0.848 | 5.6 | 12% / 19% | 9.9 | +0.60 |
| TLT | -0.066 / +0.076 | 0.0059 / 0.0180 | 0.939 / 0.816 | 2.2 | 20% / 20% | 3.5 | +0.23 |
| XLE | -0.087 / -0.220 | 0.0110 / 0.0358 | 0.976 / 0.893 | 4.1 | 15% / 27% | 6.5 | +0.52 |
| XLF | -0.158 / -0.251 | 0.0122 / 0.0586 | 0.980 / 0.907 | 11.0 | 16% / 16% | 17.5 | +0.62 |
| XLK | -0.126 / -0.212 | 0.0094 / 0.0334 | 0.981 / 0.923 | 3.7 | 17% / 22% | 7.4 | +0.56 |
| XLV | -0.114 / -0.206 | 0.0083 / 0.0345 | 0.975 / 0.898 | 2.9 | 17% / 17% | 6.1 | +0.39 |

Vega correction per unit phi at delta 0.5, a + b/2 + c/4 (European calls; mv = terminal-variance fit, hw = Hull & White's daily regression):

| Underlying | mv blind | mv S (stakes) low / high | mv V (stakes) calm / volatile | hw blind | hw S (stakes) low / high |
|---|---|---|---|---|---|
| AAPL | -0.015 | +0.027 / -0.068 | -0.035 / -0.010 | -0.150 | -0.105 / -0.210 |
| IWM | +0.030 | +0.043 / -0.122 | -0.051 / +0.020 | -0.113 | -0.104 / -0.128 |
| NVDA | +0.156 | -0.053 / +0.517 | +0.115 / +0.148 | -0.032 | -0.076 / +0.056 |
| QQQ | -0.094 | -0.056 / -0.185 | -0.076 / -0.146 | -0.153 | -0.130 / -0.187 |
| SPY | -0.077 | +0.011 / -0.260 | -0.115 / -0.102 | -0.183 | -0.144 / -0.218 |
| TLT | +0.075 | -0.062 / +0.224 | +0.029 / +0.103 | -0.021 | -0.053 / +0.035 |
| XLE | -0.030 | +0.014 / -0.112 | +0.092 / -0.171 | -0.155 | -0.090 / -0.216 |
| XLF | -0.101 | -0.131 / -0.050 | -0.007 / -0.121 | -0.204 | -0.165 / -0.219 |
| XLK | +0.025 | +0.012 / -0.060 | +0.170 / -0.104 | -0.178 | -0.161 / -0.208 |
| XLV | +0.008 | +0.017 / -0.077 | +0.165 / -0.115 | -0.152 | -0.132 / -0.202 |
