# X10: the corrected SPY panel, inspected before any learning run

Source: CORRECTED_PANEL/episodes/SPY_contract_episodes_v3.npz (licensed WRDS data, not in the repository); aggregates only. Units: prices normalised by each episode's first spot (S0 = 1).

Schedule: first start 2005-01-10, last end 2025-08-28; start spacing median 1 calendar days (consecutive episodes overlap); per year 89-168 episodes. R3's splits (train: episodes ending before 2016; val 2016-2018; analysis 2019-2021; calibration 2022-2024; test from 2025), 35 episodes straddling a boundary dropped.

| Check | Result | Detail |
|---|---|---|
| 1a shapes | PASS | 2641 episodes, 20 steps (21 dates) |
| 1b finite | PASS | none |
| 1c dates | PASS | strictly increasing in every episode; calendar gap between steps: median 1 d, max 4 d, gaps > 4 d: 0 of 52820 |
| 2a at the money | PASS | strike/S0 median 1.0000, 1st-99th pct 0.9960-1.0040 |
| 2b expiry after the episode | PASS | days to expiry at start median 32 (range 28-45); at the end median 3 (range 0-17) |
| 3a premium = first price | PASS | max |premium - option price at t0| = 0.00e+00; premium/S0 median 0.0175 |
| 3b terminal value >= intrinsic | PASS | time value at the end / S0: median 0.0011, min -0.0000; episodes ending at expiry: 321 |
| 3c payoff range | PASS | (premium - terminal)/S0: mean +0.00445, 1st pct -0.0439, 99th +0.0468 |
| 4 gains = price change + dividend | PASS | |g - dS|/S median 2.5e-07; 81 distinct ex-days with a residual > 1 bp (3.9 a year), 100% positive, median 47.2 bp |
| 5a delta in [0, 1] | PASS | min 0.002, max 1.000; at the start median 0.516 |
| 5b delta = BS delta from the panel's ivol | PASS | correlation 0.9967, median |diff| 0.0062 (BS with zero rates and dividends) |
| 6 implied vol | PASS | ivol median 0.147 (1st-99th pct 0.075-0.506); realised vol over the episode median 0.136; implied - realised median +0.012 |
| 7 R3's delta hedge reproduced | PASS | analysis cvar05 -0.017451 (R3 -0.017451); analysis cvar50 -0.003115 (R3 -0.003115); analysis mean +0.000987 (R3 +0.000987); calibration cvar05 -0.009409 (R3 -0.009409); calibration cvar50 -0.001820 (R3 -0.001820); calibration mean +0.001539 (R3 +0.001539); test cvar05 -0.027059 (R3 -0.027059); test cvar50 -0.009617 (R3 -0.009617); test mean -0.002396 (R3 -0.002396) |
| 8 gym accounting = R3's | PASS | max |gym - (R3 + terminal cost)| over delta, unhedged and random positions: 6.2e-17; R3's terminal liquidation cost for the delta hedge: mean 1.12 bp of S0 |

| Split | Episodes | Start | End | Unhedged CVaR50 / CVaR5 | Delta hedge CVaR50 / CVaR5 (gym accounting) |
|---|---|---|---|---|---|
| train | 1379 | 2005-01-10 | 2015-12-31 | -0.00976 / -0.04168 | -0.00240 / -0.01607 |
| val | 387 | 2016-01-04 | 2018-12-24 | -0.00367 / -0.01830 | -0.00337 / -0.01327 |
| analysis | 348 | 2019-02-05 | 2021-12-31 | -0.00861 / -0.02795 | -0.00302 / -0.01740 |
| calibration | 388 | 2022-01-05 | 2024-12-31 | -0.00566 / -0.03605 | -0.00175 / -0.00937 |
| test | 104 | 2025-01-02 | 2025-08-28 | -0.01568 / -0.04891 | -0.00957 / -0.02699 |

