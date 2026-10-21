# I3 (A3) numerical checks of the propositions

Statements and proofs: `docs/theory/propositions.pdf`. Every row below is recomputed by `python scripts/check_i3_propositions.py`.

| Prop | Check | Value | Expected | OK |
|---|---|---|---|---|
| P1 | regret identity L(a)-L(a*) = Kbar (a-a*)^2, max error (2000 random instances) | 8.527e-14 | ~0 | ✓ |
| P1 | averaging regret formula, max error | 1.776e-15 | ~0 | ✓ |
| P1 | MAP regret formula, max error | 3.553e-15 | ~0 | ✓ |
| P1 | QMDP vs stakes weighting of unclipped libraries, max |diff| (11 worlds) | 3.553e-15 | ~0 | ✓ |
| P1 | SIW(lambda=0) vs stakes weighting, max |diff| (11 worlds) | 2.22e-16 | ~0 | ✓ |
| P1 | matrix stakes: distance of the Bayes action (0, beta) from the hull of {mu_i} | 0.5 | = beta = 0.5 > 0 | ✓ |
| P2 | AO-E: max |D_0 - D_1| over t | 5.551e-17 | ~0 (rounding) | ✓ |
| P2 | AO-E: max |mu_0 + mu_1| over t, x | 3.331e-16 | ~0 (rounding) | ✓ |
| P2 | AO-E: max per-episode |cost(avg) - cost(no control)| (I2 tape, 4000 episodes) | 7.105e-15 | ~0 | ✓ |
| P2 | AO-E: max per-episode |cost(stakes) - cost(no control)| (I2 tape, 4000 episodes) | 1.066e-14 | ~0 | ✓ |
| P2 | AO-E: max per-episode |cost(qmdp) - cost(no control)| (I2 tape, 4000 episodes) | 1.255e-09 | ~0 | ✓ |
| P2 | AO-E: averaging, max |a_t| and max |b_t - 1/2| over 500 paths | 6.883e-15 | ~0 | ✓ |
| P2 | dev_E1-S: max |D_0 - D_1| over t | 5.551e-17 | ~0 (rounding) | ✓ |
| P2 | dev_E1-S: max |mu_0 + mu_1| over t, x | 3.331e-16 | ~0 (rounding) | ✓ |
| P2 | dev_E1-S: max per-episode |cost(avg) - cost(no control)| (I2 tape, 4000 episodes) | 1.315e-13 | ~0 | ✓ |
| P2 | dev_E1-S: max per-episode |cost(stakes) - cost(no control)| (I2 tape, 4000 episodes) | 7.638e-14 | ~0 | ✓ |
| P2 | dev_E1-S: max per-episode |cost(qmdp) - cost(no control)| (I2 tape, 4000 episodes) | 2.382e-10 | ~0 | ✓ |
| P2 | dev_E1-S: averaging, max |a_t| and max |b_t - 1/2| over 500 paths | 3.003e-14 | ~0 | ✓ |
| P2 | AO-U at x=0.25: turn-off belief p* for averaging | 0.5522 | in (0,1) | ✓ |
| P2 | AO-U at x=0.25: turn-off belief p* for stakes weighting | 0.8148 | in (0,1) | ✓ |
| P2 | AO-U at x=0.25: stakes-weighted action at its p* | 0 | 0 | ✓ |
| P2 | AO-U at x=0.5: turn-off belief p* for averaging | 0.5019 | in (0,1) | ✓ |
| P2 | AO-U at x=0.5: turn-off belief p* for stakes weighting | 0.7823 | in (0,1) | ✓ |
| P2 | AO-U at x=0.5: stakes-weighted action at its p* | 1.743e-16 | 0 | ✓ |
| P2 | AO-U at x=1.0: turn-off belief p* for averaging | 0.5 | in (0,1) | ✓ |
| P2 | AO-U at x=1.0: turn-off belief p* for stakes weighting | 0.7811 | in (0,1) | ✓ |
| P2 | AO-U at x=1.0: stakes-weighted action at its p* | 1.739e-16 | 0 | ✓ |
| P3 | AO-E: max_x |delta(x)|/2, lower bound on a belief-linear rule's worst action error | 0.5 | large in AO, small elsewhere | ✓ |
| P3 | AO-U: max_x |delta(x)|/2, lower bound on a belief-linear rule's worst action error | 0.5 | large in AO, small elsewhere | ✓ |
| P3 | AS-E: max_x |delta(x)|/2, lower bound on a belief-linear rule's worst action error | 0.06667 | large in AO, small elsewhere | ✓ |
| P3 | AS-U: max_x |delta(x)|/2, lower bound on a belief-linear rule's worst action error | 0.1083 | large in AO, small elsewhere | ✓ |
| P3 | XO-E: max_x |delta(x)|/2, lower bound on a belief-linear rule's worst action error | 0.06667 | large in AO, small elsewhere | ✓ |
| P3 | XO-U: max_x |delta(x)|/2, lower bound on a belief-linear rule's worst action error | 0.1417 | large in AO, small elsewhere | ✓ |
| P3 | XS-E: max_x |delta(x)|/2, lower bound on a belief-linear rule's worst action error | 0.03333 | large in AO, small elsewhere | ✓ |
| P3 | XS-U: max_x |delta(x)|/2, lower bound on a belief-linear rule's worst action error | 0.075 | large in AO, small elsewhere | ✓ |
| P4 | XS-E: max over states of the spread of I(z; x' | a) across actions | 2.776e-16 | ~0 | ✓ |
| P4 | XS-E: max |SIW - stakes| action, all lambda and kappa in the grids | 2.22e-16 | ~0 | ✓ |
| P4 | XS-E: max per-episode |cost(SIW) - cost(stakes)| (I2 tape) | 1.374e-12 | ~0 | ✓ |
| P4 | XS-U: max over states of the spread of I(z; x' | a) across actions | 2.776e-16 | ~0 | ✓ |
| P4 | XS-U: max |SIW - stakes| action, all lambda and kappa in the grids | 2.22e-16 | ~0 | ✓ |
| P4 | XS-U: max per-episode |cost(SIW) - cost(stakes)| (I2 tape) | 5.324e-11 | ~0 | ✓ |
| P4 | XO-E: max over states of the spread of I(z; x' | a) across actions | 1.943e-16 | ~0 | ✓ |
| P4 | XO-E: max |SIW - stakes| action, all lambda and kappa in the grids | 1.11e-16 | ~0 | ✓ |
| P4 | XO-E: max per-episode |cost(SIW) - cost(stakes)| (I2 tape) | 1.776e-15 | ~0 | ✓ |
| P4 | XO-U: max over states of the spread of I(z; x' | a) across actions | 2.776e-16 | ~0 | ✓ |
| P4 | XO-U: max |SIW - stakes| action, all lambda and kappa in the grids | 2.22e-16 | ~0 | ✓ |
| P4 | XO-U: max per-episode |cost(SIW) - cost(stakes)| (I2 tape) | 3.553e-15 | ~0 | ✓ |
| P5 | max I / [p(1-p)(g0-g1)^2 a^2 / (2 sigma^2)] over action-revealed worlds | 1 | <= 1 | ✓ |
| P5 | AO-E: Lyapunov exponent of the averaging trap (linearized, per step) | -0.1469 | < 0: trap attracts | ✓ |
| P5 | AO-E: avg, fraction of steps with |b - 1/2| < 0.1 (start b0 = 0.95) | 0.699 | avg high, map low | ✓ |
| P5 | AO-E: map, fraction of steps with |b - 1/2| < 0.1 (start b0 = 0.95) | 0.01026 | avg high, map low | ✓ |
| P5 | dev_E1-S: Lyapunov exponent of the averaging trap (linearized, per step) | -0.03757 | < 0: trap attracts | ✓ |
| P5 | dev_E1-S: avg, fraction of steps with |b - 1/2| < 0.1 (start b0 = 0.95) | 0.4309 | avg high, map low | ✓ |
| P5 | dev_E1-S: map, fraction of steps with |b - 1/2| < 0.1 (start b0 = 0.95) | 0.00848 | avg high, map low | ✓ |
| P6 | AO-E: lambda_crit = 2 k sigma^2 / g^2 | 0.2083 |  | ✓ |
| P6 | AO-E: max |SIW action| at b = 1/2 with lambda = 0.95 lambda_crit | 0 | 0 | ✓ |
| P6 | AO-E: min |SIW action| at b = 1/2 with lambda = 1.05 lambda_crit | 0.1595 | > 0 | ✓ |
| P6 | AO-E: kappa_crit = sigma^2 / (2 g^2 a_max^2) | 0.2551 |  | ✓ |
| P6 | AO-E: max |SIW action| at b = 1/2, saturated libraries, kappa = 0.95 kappa_crit | 0 | 0 | ✓ |
| P6 | AO-E: min |SIW action| at b = 1/2, saturated libraries, kappa = 1.05 kappa_crit | 0.1595 | > 0 | ✓ |
| P6 | dev_E1-S: lambda_crit = 2 k sigma^2 / g^2 | 0.07499 |  | ✓ |
| P6 | dev_E1-S: max |SIW action| at b = 1/2 with lambda = 0.95 lambda_crit | 0 | 0 | ✓ |
| P6 | dev_E1-S: min |SIW action| at b = 1/2 with lambda = 1.05 lambda_crit | 0.09586 | > 0 | ✓ |
| P6 | dev_E1-S: kappa_crit = sigma^2 / (2 g^2 a_max^2) | 0.09184 |  | ✓ |
| P6 | dev_E1-S: max |SIW action| at b = 1/2, saturated libraries, kappa = 0.95 kappa_crit | 0 | 0 | ✓ |
| P6 | dev_E1-S: min |SIW action| at b = 1/2, saturated libraries, kappa = 1.05 kappa_crit | 0.096 | > 0 | ✓ |
| P6 | dev_E1-S, pre-registered I2 grid: REC of SIW at lambda = 0.05 (< lambda_crit) minus REC at lambda = 0 | -4.47e-05 | ~0 (both trapped; tolerance 0.1% of the Bayes cost) | ✓ |
| P6 | dev_E1-S, pre-registered I2 grid: REC of SIW at lambda = 0.1 (> lambda_crit) | 0.05751 | small (escaped) | ✓ |
| P6 | dev_E1-S, pre-registered I2 grid: REC of SIW at lambda = 0 (trapped, = averaging) | 2.527 | large | ✓ |
| P6 | AO-E post-hoc sweep: min REC of SIW over lambda below its threshold | 2.342 | = no-control REC (trapped) | ✓ |
| P6 | AO-E post-hoc sweep: max REC of SIW over lambda >= 1.2 x threshold | 0.06109 | small | ✓ |
| P6 | AO-E post-hoc sweep: min REC of SIW over kappa below its threshold | 2.342 | = no-control REC (trapped) | ✓ |
| P6 | AO-E post-hoc sweep: max REC of SIW over kappa >= 1.2 x threshold | 0.0506 | small | ✓ |

## P3: lower bound on a belief-linear rule's action error (refined Bayes DP, t = 0)

| World | max over x of abs(delta)/2 | mean under the uncontrolled state law | mean abs a*(x, 1/2) |
|---|---|---|---|
| AO-E | 0.500 | 0.344 | 0.687 |
| AO-U | 0.500 | 0.426 | 0.867 |
| AS-E | 0.067 | 0.012 | 0.514 |
| AS-U | 0.108 | 0.046 | 0.623 |
| XO-E | 0.067 | 0.011 | 0.538 |
| XO-U | 0.142 | 0.072 | 0.544 |
| XS-E | 0.033 | 0.003 | 0.445 |
| XS-U | 0.075 | 0.038 | 0.520 |

## P6: SIW in AO-E as a function of the information weight (post hoc, not used for selection)

| Form | Weight | REC | s.e. |
|---|---|---|---|
| kappa | 0 | +234.2% | 1.9% |
| kappa | 0.1 | +234.2% | 1.9% |
| kappa | 0.2 | +234.2% | 1.9% |
| kappa | 0.24 | +234.2% | 1.9% |
| kappa | 0.27 | +15.2% | 0.3% |
| kappa | 0.3 | +10.8% | 0.3% |
| kappa | 0.4 | +5.1% | 0.3% |
| kappa | 0.5 | +3.1% | 0.2% |
| kappa | 0.75 | +1.8% | 0.2% |
| kappa | 1 | +1.8% | 0.2% |
| kappa | 2 | +1.7% | 0.2% |
| kappa | 4 | +1.5% | 0.2% |
| lambda | 0 | +234.2% | 1.9% |
| lambda | 0.05 | +234.2% | 1.9% |
| lambda | 0.1 | +234.2% | 1.9% |
| lambda | 0.15 | +234.2% | 1.9% |
| lambda | 0.18 | +234.2% | 1.9% |
| lambda | 0.2 | +234.3% | 1.9% |
| lambda | 0.22 | +9.4% | 0.3% |
| lambda | 0.25 | +6.1% | 0.3% |
| lambda | 0.3 | +3.6% | 0.2% |
| lambda | 0.4 | +1.8% | 0.2% |
| lambda | 0.5 | +1.3% | 0.2% |
| lambda | 0.75 | +1.4% | 0.2% |
| lambda | 1 | +1.5% | 0.2% |
| lambda | 1.5 | +1.5% | 0.2% |
| lambda | 2 | +1.5% | 0.2% |
