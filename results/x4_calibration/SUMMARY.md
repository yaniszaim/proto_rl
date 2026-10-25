# X4 calibration: market regimes and allocation (validation period only)

HMM fitted on 1927-1990 daily excess returns: calm mean +16.8%/yr, vol 9.5%/yr; volatile mean -33.9%/yr, vol 31.7%/yr; stay probabilities 0.9869, 0.9476. Risk aversion gamma = 2.41 (one-regime allocation 1). Regime-known allocations: calm 1.50, volatile 0.00 (cap 1.5). Belief uncertain (0.1 < P(calm) < 0.9) on 30% of validation days. Trading cost 5 bp per unit.

## validation 1991-2007

| Rule | CE (annual) | Mean | Vol | Sharpe | CVaR5 (daily) | Max drawdown | Turnover/yr | Mean allocation |
|---|---|---|---|---|---|---|---|---|
| avg | +3.84% | +6.49% | 14.81% | 0.44 | -2.26% | -54.1% | 29.6 | 1.12 |
| map | +1.96% | +5.08% | 16.08% | 0.32 | -2.56% | -64.5% | 29.6 | 1.13 |
| stakes_curvature | +2.48% | +3.70% | 10.03% | 0.37 | -1.60% | -35.7% | 27.8 | 0.76 |
| stakes_regret | +3.21% | +5.63% | 14.16% | 0.40 | -2.27% | -51.9% | 26.5 | 1.02 |
| hold_market | +5.46% | +8.43% | 15.66% | 0.54 | -2.28% | -54.1% | 0.0 | 1.00 |
| one_regime | +5.46% | +8.42% | 15.65% | 0.54 | -2.28% | -54.1% | 0.0 | 1.00 |

## 1991-1999

| Rule | CE (annual) | Mean | Vol | Sharpe | CVaR5 (daily) | Max drawdown | Turnover/yr | Mean allocation |
|---|---|---|---|---|---|---|---|---|
| avg | +11.79% | +14.42% | 14.72% | 0.98 | -2.21% | -18.1% | 23.7 | 1.25 |
| map | +11.16% | +14.18% | 15.80% | 0.90 | -2.42% | -25.4% | 22.9 | 1.27 |
| stakes_curvature | +7.21% | +8.52% | 10.42% | 0.82 | -1.61% | -13.0% | 27.4 | 0.89 |
| stakes_regret | +10.12% | +12.66% | 14.47% | 0.87 | -2.22% | -22.8% | 24.0 | 1.19 |
| hold_market | +13.32% | +15.41% | 13.13% | 1.17 | -1.93% | -22.8% | 0.0 | 1.00 |
| one_regime | +13.31% | +15.40% | 13.12% | 1.17 | -1.93% | -22.8% | 0.0 | 1.00 |

## 2000-2007

| Rule | CE (annual) | Mean | Vol | Sharpe | CVaR5 (daily) | Max drawdown | Turnover/yr | Mean allocation |
|---|---|---|---|---|---|---|---|---|
| avg | -5.15% | -2.47% | 14.90% | -0.17 | -2.30% | -53.6% | 36.2 | 0.98 |
| map | -8.45% | -5.21% | 16.37% | -0.32 | -2.67% | -62.9% | 37.2 | 0.97 |
| stakes_curvature | -2.87% | -1.76% | 9.55% | -0.18 | -1.58% | -33.6% | 28.3 | 0.61 |
| stakes_regret | -4.61% | -2.31% | 13.79% | -0.17 | -2.31% | -47.8% | 29.4 | 0.82 |
| hold_market | -3.43% | +0.52% | 18.10% | 0.03 | -2.55% | -54.1% | 0.0 | 1.00 |
| one_regime | -3.42% | +0.52% | 18.08% | 0.03 | -2.54% | -54.1% | 0.0 | 1.00 |

## Certainty-equivalent differences, validation 1991-2007 (paired circular block bootstrap, 63-day blocks)

| Comparison | CE difference (annual) | 95% interval |
|---|---|---|
| stakes_regret minus avg | -0.63% | [-3.29%, +2.07%] |
| stakes_regret minus map | +1.25% | [-2.04%, +4.59%] |
| stakes_curvature minus avg | -1.36% | [-4.48%, +1.69%] |
| stakes_regret minus one_regime | -2.25% | [-7.51%, +2.67%] |
| avg minus one_regime | -1.62% | [-5.35%, +1.96%] |
| stakes_regret minus stakes_curvature | +0.73% | [-1.72%, +3.04%] |

## Variants fixed in advance (annual certainty equivalent, validation 1991-2007)

| Variant | avg | map | stakes_curvature | stakes_regret | hold_market | one_regime |
|---|---|---|---|---|---|---|
| baseline (daily, gamma, 5 bp) | +3.84% | +1.96% | +2.48% | +3.21% | +5.46% | +5.46% |
| weekly rebalancing | +3.66% | +2.68% | +2.89% | +3.38% | +5.46% | +5.46% |
| twice as risk averse | +1.19% | -1.16% | +1.27% | +0.52% | +2.50% | +2.73% |
| 1 bp trading cost | +5.03% | +3.15% | +3.59% | +4.27% | +5.46% | +5.46% |
