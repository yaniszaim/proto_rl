# R2 calibration: hidden price regimes and battery arbitrage (SA1; train FY2020-23, validation FY2024)

**Primary quantity** V_R (validation profit of the regime-forecast policy over the AR-persistence policy): **+1.7% [-2.4%, +4.9%]** -> **small** (rule: material if V_R >= +5% and the interval excludes 0).

| Candidate | Baseline | Profit change | 95% interval | Days better |
|---|---|---|---|---|
| regime | ar | +1.7% | [-2.4%, +4.9%] | 206/366 |
| regime | profile | +12.5% | [+3.8%, +29.3%] | 226/366 |
| ar | profile | +10.6% | [+0.6%, +31.0%] | 194/366 |
| regime_map | ar | +0.8% | [-3.4%, +4.0%] | 204/366 |
| regime | regime_map | +0.8% | [+0.1%, +1.8%] | 115/366 |

Validation totals (1 MW / 2 MWh battery):

| Policy | Profit | Share of perfect foresight | MWh discharged |
|---|---|---|---|
| pf | $267,805 | 100.0% | 1,743 |
| profile | $134,647 | 50.3% | 1,351 |
| ar | $148,986 | 55.6% | 1,235 |
| regime | $151,461 | 56.6% | 1,056 |
| regime_map | $150,241 | 56.1% | 1,080 |

AR(1) on deseasonalised asinh price: rho = 0.898. Regimes (3-state HMM, training; smoothed most likely state; filtered vs smoothed agreement on validation 91.1%):

| State | Mean y | Sd y | Expected duration (h) | Share train | Share val (filtered) | Mean price | Share < 0 | Share > $300 |
|---|---|---|---|---|---|---|---|---|
| 0 | -0.02 | 0.29 | 9.3 | 45.3% | 37.7% | $58 | 1.6% | 0.0% |
| 1 | +1.02 | 0.59 | 10.8 | 28.4% | 30.7% | $221 | 0.2% | 15.9% |
| 2 | -1.07 | 0.59 | 7.9 | 26.3% | 31.6% | $-21 | 57.2% | 0.0% |

Perfect-foresight net discharge (MW, + = discharge) by hour of day and smoothed regime (training):

| Hour | state 0 | state 1 | state 2 |
|---|---|---|---|
| 00 | +0.06 | +0.13 | +0.03 |
| 01 | -0.09 | -0.00 | -0.22 |
| 02 | -0.27 | -0.19 | -0.49 |
| 03 | -0.40 | -0.33 | -0.64 |
| 04 | -0.21 | -0.14 | -0.46 |
| 05 | +0.14 | +0.18 | -0.06 |
| 06 | +0.34 | +0.45 | +0.20 |
| 07 | +0.20 | +0.46 | -0.01 |
| 08 | +0.15 | +0.31 | -0.22 |
| 09 | -0.05 | +0.11 | -0.34 |
| 10 | -0.20 | -0.05 | -0.32 |
| 11 | -0.32 | -0.16 | -0.40 |
| 12 | -0.35 | -0.18 | -0.47 |
| 13 | -0.37 | -0.18 | -0.46 |
| 14 | -0.24 | -0.13 | -0.44 |
| 15 | -0.06 | -0.01 | -0.30 |
| 16 | +0.02 | +0.15 | -0.22 |
| 17 | +0.32 | +0.47 | -0.05 |
| 18 | +0.60 | +0.69 | +0.31 |
| 19 | +0.27 | +0.31 | +0.22 |
| 20 | +0.09 | +0.07 | +0.11 |
| 21 | -0.05 | -0.06 | -0.14 |
| 22 | -0.07 | -0.07 | -0.34 |
| 23 | +0.13 | +0.14 | +0.14 |
