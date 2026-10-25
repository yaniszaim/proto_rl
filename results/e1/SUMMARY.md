# E1 (cheap part): robustness and limits with ideal libraries

## Frozen agents under shifted conditions
Nominal libraries, tracker and weight; REC against the shifted world's own Bayes agent. Pre-registered: SIW below averaging under every shift in AO-E and AO-U -> 12/12 (**MET**).

| World | Shift | SIW | Averaging | Stakes | MAP |
|---|---|---|---|---|---|
| AO-E | gains x0.8 | +3.2% | +196.7% | +196.7% | +3.2% |
| AO-E | gains x1.2 | +2.3% | +260.8% | +260.8% | +2.2% |
| AO-E | noise x0.5 | +26.3% | +256.4% | +256.4% | +26.3% |
| AO-E | noise x2 | +27.3% | +146.0% | +146.0% | +27.4% |
| AO-E | persistence 0.95 | +5.7% | +170.8% | +170.8% | +5.7% |
| AO-E | persistence 0.995 | +3.9% | +302.0% | +302.0% | +3.8% |
| AO-U | gains x0.8 | +3.9% | +197.3% | +106.8% | +16.8% |
| AO-U | gains x1.2 | +2.3% | +185.2% | +96.3% | +16.0% |
| AO-U | noise x0.5 | +17.3% | +282.2% | +177.3% | +57.3% |
| AO-U | noise x2 | +30.2% | +97.3% | +74.8% | +42.6% |
| AO-U | persistence 0.95 | +5.1% | +169.7% | +105.0% | +19.6% |
| AO-U | persistence 0.995 | +3.9% | +219.4% | +94.3% | +14.3% |
| XO-U | gains x0.8 | +4.5% | +8.2% | +4.5% | +10.7% |
| XO-U | gains x1.2 | +3.9% | +6.7% | +3.9% | +13.9% |
| XO-U | noise x0.5 | +6.8% | +14.8% | +6.8% | +25.5% |
| XO-U | noise x2 | +2.7% | +5.7% | +2.7% | +8.6% |
| XO-U | persistence 0.95 | +2.1% | +8.6% | +2.1% | +17.0% |
| XO-U | persistence 0.995 | +1.0% | +2.0% | +1.0% | +4.0% |

## SIW's information weight (kappa = nu x kappa_crit), ideal libraries, REC vs I2's Bayes runs
Pre-registered: worst-case REC within 5 points of the chosen nu = 12's for every nu from 6 to 24 -> **MET**.

| World | nu 3 | nu 6 | nu 12 | nu 24 | nu 48 |
|---|---|---|---|---|---|
| AO-E | +1.7% | +1.7% | +1.6% | +1.5% | +1.5% |
| AO-U | +4.0% | +2.2% | +1.9% | +2.3% | +3.9% |
| XO-E | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% |
| XO-U | +0.1% | +0.1% | +0.1% | +0.1% | +0.1% |
| XS-E | -0.1% | -0.1% | -0.1% | -0.1% | -0.1% |
| XS-U | -0.0% | -0.0% | -0.0% | -0.0% | -0.0% |
| AS-E | +0.0% | +0.2% | +0.7% | +1.6% | +2.7% |
| AS-U | +0.1% | +0.3% | +0.6% | +1.1% | +1.8% |
| worst | +4.0% | +2.2% | +1.9% | +2.3% | +3.9% |

## Compute cost per decision (AO-E, 4000 states, one CPU thread)

| Rule | Microseconds per decision |
|---|---|
| siw | 223.7 |
| avg | 0.1 |
| stakes | 0.1 |
| map | 0.2 |
