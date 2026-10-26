# B1b: SIW with learned libraries, regime hidden, corrected recipe (case refresh)

Information weight kappa = nu x kappa_crit with nu* = 12.0, frozen from B1 (chosen on development worlds).

**Success criterion (plan B1):** the first three predictions hold (the B1 success criterion of the plan) -> **NOT MET**.

| Prediction | Pass | Detail |
|---|---|---|
| siw_near_bayes | ✓ | AO-E +2.7% (upper +4.0%), AO-U +3.0% (upper +4.3%), XO-E +3.4% (upper +4.1%), XO-U +4.8% (upper +5.6%) |
| avg_fails_opposite | ✓ | AO-E +100.1%, AO-U +102.3% |
| map_loses_unequal | ✗ | AO-U MAP-SIW +10.6%, XO-U MAP-SIW +0.3%, XS-U MAP-SIW -3.2%, AS-U MAP-SIW +0.8% |
| siw_robust_noise | ✓ | AO-E noise x2: SIW +4.4% |
| siw_controls | ✗ | AS-E +1.6%, AS-U +1.7%, XS-E +3.6%, XS-U +10.2% |

## REC vs Bayes (mean over seeds [95% t-interval]; fidelity = each library alone vs the oracle)

| World | Rule | Stakes | Seeds | REC | Worst seed | Library fidelity | Detection delay |
|---|---|---|---|---|---|---|---|
| AO-E | avg | exact | 5 | +100.1% [+88.8%, +111.3%] | +109.1% | +19.3% | 9.4 |
| AO-E | map | exact | 5 | +2.4% [+1.5%, +3.3%] | +3.2% | +3.0% | 3.3 |
| AO-E | siw | exact | 5 | +2.7% [+1.3%, +4.0%] | +4.1% | +3.3% | 3.3 |
| AO-E-noise2 | siw | exact | 5 | +4.4% [+1.5%, +7.4%] | +7.6% | +1.8% | 5.5 |
| AO-U | avg | exact | 5 | +102.3% [+77.7%, +126.8%] | +123.9% | +33.8% | 6.7 |
| AO-U | map | exact | 5 | +13.7% [+13.3%, +14.0%] | +14.2% | +3.2% | 3.0 |
| AO-U | siw | exact | 5 | +3.0% [+1.8%, +4.3%] | +4.4% | +3.6% | 3.0 |
| AS-E | avg | exact | 3 | +1.5% [-0.1%, +3.1%] | +1.9% | +2.7% | 19.5 |
| AS-E | map | exact | 3 | +2.1% [+0.8%, +3.4%] | +2.6% | +2.1% | 18.7 |
| AS-E | siw | exact | 3 | +1.6% [+0.9%, +2.3%] | +1.9% | +3.5% | 18.4 |
| AS-U | avg | exact | 3 | +2.2% [+1.0%, +3.4%] | +2.8% | +3.5% | 13.8 |
| AS-U | map | exact | 3 | +2.5% [-0.1%, +5.1%] | +3.7% | +2.6% | 13.9 |
| AS-U | siw | exact | 3 | +1.7% [+0.4%, +2.9%] | +2.2% | +3.1% | 12.7 |
| XO-E | avg | exact | 5 | +3.3% [+2.2%, +4.3%] | +4.1% | +5.6% | 5.2 |
| XO-E | map | exact | 5 | +4.0% [+2.5%, +5.6%] | +6.0% | +5.8% | 5.2 |
| XO-E | siw | exact | 5 | +3.4% [+2.6%, +4.1%] | +3.9% | +6.2% | 5.2 |
| XO-U | avg | exact | 5 | +5.2% [+3.0%, +7.5%] | +7.7% | +10.8% | 4.1 |
| XO-U | map | exact | 5 | +5.1% [+4.4%, +5.8%] | +6.0% | +10.5% | 4.1 |
| XO-U | siw | exact | 5 | +4.8% [+4.0%, +5.6%] | +5.3% | +9.0% | 4.1 |
| XS-E | avg | exact | 3 | +3.6% [+1.6%, +5.5%] | +4.2% | +5.9% | 7.3 |
| XS-E | map | exact | 3 | +2.9% [+0.9%, +5.0%] | +3.8% | +6.5% | 7.3 |
| XS-E | siw | exact | 3 | +3.6% [+1.7%, +5.5%] | +4.2% | +5.6% | 7.3 |
| XS-U | avg | exact | 3 | +9.2% [+2.1%, +16.3%] | +12.2% | +18.2% | 7.3 |
| XS-U | map | exact | 3 | +7.0% [+2.2%, +11.7%] | +9.1% | +13.7% | 7.3 |
| XS-U | siw | exact | 3 | +10.2% [-1.6%, +22.0%] | +14.7% | +12.8% | 7.3 |
