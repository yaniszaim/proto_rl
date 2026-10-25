# I5 (A5) real-data regime reanalysis

Protocol pre-registered in `docs/decision_log.md` (2026-10-21). Inputs are licensed and stay outside the repository; this folder holds aggregates only.

## Regime models (2-state HMM, 2005–2018 daily log returns)

| Underlying | Calm vol (annual) | Volatile vol (annual) | P(stay calm) | P(stay volatile) | Share volatile (train) |
|---|---|---|---|---|---|
| AAPL | 19.9% | 48.5% | 0.964 | 0.931 | 31% |
| IWM | 15.6% | 40.1% | 0.993 | 0.978 | 22% |
| NVDA | 28.9% | 74.4% | 0.967 | 0.922 | 26% |
| QQQ | 13.1% | 32.5% | 0.989 | 0.969 | 25% |
| SPY | 10.1% | 31.8% | 0.983 | 0.955 | 25% |
| TLT | 9.8% | 18.5% | 0.994 | 0.991 | 38% |
| XLE | 19.0% | 48.3% | 0.992 | 0.971 | 21% |
| XLF | 14.8% | 61.8% | 0.990 | 0.963 | 20% |
| XLK | 13.2% | 35.9% | 0.991 | 0.964 | 18% |
| XLV | 10.9% | 27.0% | 0.986 | 0.954 | 21% |

## Pooled over the 10 underlyings (average of per-underlying statistics; 95% block-bootstrap intervals)

| Liability | Model selection | Metric | Calm | Volatile | Volatile − calm | Clear dependence? | Underlyings with volatile > calm |
|---|---|---|---|---|---|---|---|
| european_call | selected by validation mean | mean_difference | +0.0046 [+0.0020, +0.0074] | +0.0025 [-0.0055, +0.0100] | -0.0021 [-0.0094, +0.0047] | no | 5/10 |
| european_call | selected by validation mean | cvar05_difference | +0.0168 [+0.0062, +0.0254] | -0.0181 [-0.0318, +0.0079] | -0.0349 [-0.0466, -0.0081] | yes | 3/10 |
| european_call | selected by validation CVaR5 | mean_difference | +0.0022 [-0.0007, +0.0054] | -0.0001 [-0.0073, +0.0070] | -0.0023 [-0.0089, +0.0044] | no | 4/10 |
| european_call | selected by validation CVaR5 | cvar05_difference | +0.0243 [+0.0118, +0.0338] | +0.0070 [-0.0067, +0.0192] | -0.0173 [-0.0279, -0.0048] | yes | 4/10 |
| asian_call | selected by validation mean | mean_difference | +0.0050 [+0.0029, +0.0072] | +0.0053 [-0.0002, +0.0106] | +0.0003 [-0.0049, +0.0053] | no | 6/10 |
| asian_call | selected by validation mean | cvar05_difference | +0.0076 [-0.0025, +0.0153] | -0.0154 [-0.0291, +0.0024] | -0.0230 [-0.0364, -0.0036] | yes | 2/10 |
| asian_call | selected by validation CVaR5 | mean_difference | +0.0024 [+0.0003, +0.0046] | +0.0019 [-0.0028, +0.0064] | -0.0005 [-0.0051, +0.0038] | no | 6/10 |
| asian_call | selected by validation CVaR5 | cvar05_difference | +0.0126 [+0.0029, +0.0196] | -0.0055 [-0.0174, +0.0053] | -0.0182 [-0.0292, -0.0052] | yes | 3/10 |

Positive differences mean ProtoHedge is better (higher offset, or a less negative tail).

## Per underlying: CVaR5 difference, model selected by validation mean

| Liability | Underlying | Volatile episodes | Calm | Volatile | Volatile − calm |
|---|---|---|---|---|---|
| european_call | AAPL | 159/711 | +0.0398 | +0.0296 | -0.0102 [-0.0368, +0.0130] |
| european_call | IWM | 239/713 | +0.0163 | +0.0126 | -0.0037 [-0.0242, +0.0193] |
| european_call | NVDA | 295/644 | -0.0069 | +0.0079 | +0.0149 [-0.0259, +0.0546] |
| european_call | QQQ | 329/692 | +0.0073 | +0.0148 | +0.0075 [-0.0081, +0.0196] |
| european_call | SPY | 247/713 | +0.0205 | +0.0282 | +0.0077 [-0.0056, +0.0223] |
| european_call | TLT | 590/712 | +0.0272 | -0.0086 | -0.0358 [-0.0580, -0.0083] |
| european_call | XLE | 170/710 | +0.0123 | -0.2554 | -0.2677 [-0.3461, -0.0201] |
| european_call | XLF | 86/705 | +0.0343 | -0.0138 | -0.0481 [-0.0854, +0.0127] |
| european_call | XLK | 331/697 | +0.0086 | +0.0068 | -0.0017 [-0.0263, +0.0182] |
| european_call | XLV | 145/680 | +0.0085 | -0.0030 | -0.0114 [-0.0312, +0.0175] |
| asian_call | AAPL | 159/711 | +0.0292 | +0.0234 | -0.0059 [-0.0225, +0.0085] |
| asian_call | IWM | 239/713 | +0.0080 | +0.0214 | +0.0134 [-0.0001, +0.0292] |
| asian_call | NVDA | 295/644 | +0.0069 | +0.0042 | -0.0027 [-0.0904, +0.0655] |
| asian_call | QQQ | 329/692 | -0.0008 | -0.0128 | -0.0120 [-0.0287, +0.0098] |
| asian_call | SPY | 247/713 | +0.0201 | +0.0180 | -0.0021 [-0.0148, +0.0129] |
| asian_call | TLT | 590/712 | +0.0195 | +0.0045 | -0.0150 [-0.0254, -0.0033] |
| asian_call | XLE | 170/710 | +0.0037 | -0.1472 | -0.1510 [-0.2009, -0.0047] |
| asian_call | XLF | 86/705 | +0.0042 | -0.0439 | -0.0482 [-0.0691, +0.0030] |
| asian_call | XLK | 331/697 | -0.0154 | -0.0117 | +0.0037 [-0.0402, +0.0444] |
| asian_call | XLV | 145/680 | +0.0007 | -0.0100 | -0.0107 [-0.0333, +0.0157] |
