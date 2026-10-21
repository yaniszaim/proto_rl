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
| european_call | selected by validation mean | mean_difference | +0.0017 [-0.0006, +0.0045] | +0.0023 [-0.0043, +0.0086] | +0.0006 [-0.0051, +0.0061] | no | 5/10 |
| european_call | selected by validation mean | cvar05_difference | +0.0265 [+0.0131, +0.0373] | +0.0082 [-0.0061, +0.0221] | -0.0183 [-0.0287, -0.0040] | yes | 3/10 |
| european_call | selected by validation CVaR5 | mean_difference | -0.0011 [-0.0038, +0.0022] | -0.0023 [-0.0083, +0.0037] | -0.0012 [-0.0064, +0.0044] | no | 5/10 |
| european_call | selected by validation CVaR5 | cvar05_difference | +0.0331 [+0.0196, +0.0429] | +0.0225 [+0.0095, +0.0300] | -0.0105 [-0.0201, -0.0007] | yes | 3/10 |
| asian_call | selected by validation mean | mean_difference | +0.0032 [+0.0014, +0.0050] | +0.0037 [+0.0002, +0.0072] | +0.0005 [-0.0032, +0.0041] | no | 6/10 |
| asian_call | selected by validation mean | cvar05_difference | +0.0010 [-0.0057, +0.0072] | -0.0116 [-0.0195, +0.0045] | -0.0127 [-0.0220, +0.0043] | no | 6/10 |
| asian_call | selected by validation CVaR5 | mean_difference | +0.0016 [-0.0004, +0.0035] | +0.0016 [-0.0018, +0.0050] | +0.0000 [-0.0033, +0.0034] | no | 5/10 |
| asian_call | selected by validation CVaR5 | cvar05_difference | +0.0073 [+0.0001, +0.0131] | -0.0000 [-0.0066, +0.0079] | -0.0074 [-0.0147, +0.0030] | no | 6/10 |

Positive differences mean ProtoHedge is better (higher offset, or a less negative tail).

## Per underlying: CVaR5 difference, model selected by validation mean

| Liability | Underlying | Volatile episodes | Calm | Volatile | Volatile − calm |
|---|---|---|---|---|---|
| european_call | AAPL | 159/711 | +0.0322 | +0.0230 | -0.0092 [-0.0290, +0.0123] |
| european_call | IWM | 239/713 | +0.0122 | +0.0120 | -0.0002 [-0.0200, +0.0181] |
| european_call | NVDA | 295/644 | +0.0884 | +0.0712 | -0.0171 [-0.0738, +0.0406] |
| european_call | QQQ | 329/692 | +0.0097 | +0.0098 | +0.0001 [-0.0128, +0.0113] |
| european_call | SPY | 247/713 | +0.0266 | +0.0307 | +0.0041 [-0.0103, +0.0194] |
| european_call | TLT | 590/712 | +0.0314 | +0.0035 | -0.0279 [-0.0490, -0.0045] |
| european_call | XLE | 170/710 | +0.0386 | -0.0739 | -0.1125 [-0.1523, -0.0099] |
| european_call | XLF | 86/705 | +0.0295 | +0.0093 | -0.0202 [-0.0532, +0.0217] |
| european_call | XLK | 331/697 | -0.0171 | -0.0040 | +0.0131 [-0.0135, +0.0406] |
| european_call | XLV | 145/680 | +0.0135 | +0.0004 | -0.0131 [-0.0359, +0.0091] |
| asian_call | AAPL | 159/711 | +0.0092 | +0.0130 | +0.0037 [-0.0132, +0.0170] |
| asian_call | IWM | 239/713 | -0.0016 | +0.0097 | +0.0113 [-0.0004, +0.0247] |
| asian_call | NVDA | 295/644 | +0.0068 | +0.0124 | +0.0056 [-0.0413, +0.0611] |
| asian_call | QQQ | 329/692 | +0.0017 | +0.0017 | +0.0001 [-0.0110, +0.0118] |
| asian_call | SPY | 247/713 | +0.0140 | +0.0187 | +0.0047 [-0.0038, +0.0143] |
| asian_call | TLT | 590/712 | +0.0042 | -0.0035 | -0.0077 [-0.0267, +0.0080] |
| asian_call | XLE | 170/710 | +0.0085 | -0.1481 | -0.1566 [-0.1987, -0.0185] |
| asian_call | XLF | 86/705 | +0.0069 | +0.0064 | -0.0005 [-0.0099, +0.0200] |
| asian_call | XLK | 331/697 | -0.0350 | -0.0124 | +0.0226 [-0.0059, +0.0491] |
| asian_call | XLV | 145/680 | -0.0043 | -0.0144 | -0.0101 [-0.0292, +0.0135] |
