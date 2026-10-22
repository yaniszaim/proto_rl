# B1b: SIW with learned libraries, regime hidden, corrected recipe (case refresh)

Information weight kappa = nu x kappa_crit with nu* = 12.0, frozen from B1 (chosen on development worlds).

**Success criterion (plan B1):** the first three predictions hold (the B1 success criterion of the plan) -> **NOT MET**.

| Prediction | Pass | Detail |
|---|---|---|
| siw_near_bayes | ✓ | AO-E +1.9% (upper +2.6%), AO-U +2.7% (upper +3.6%), XO-E +2.8% (upper +3.1%), XO-U +5.7% (upper +8.4%) |
| avg_fails_opposite | ✓ | AO-E +105.6%, AO-U +100.5% |
| map_loses_unequal | ✗ | AO-U MAP-SIW +11.3%, XO-U MAP-SIW +0.3%, XS-U MAP-SIW -1.7%, AS-U MAP-SIW +0.6% |
| siw_robust_noise | ✓ | AO-E noise x2: SIW +1.7% |
| siw_controls | ✗ | AS-E +2.3%, AS-U +1.8%, XS-E +3.1%, XS-U +9.1% |

## REC vs Bayes (mean over seeds [95% t-interval]; fidelity = each library alone vs the oracle)

| World | Rule | Stakes | Seeds | REC | Worst seed | Library fidelity | Detection delay |
|---|---|---|---|---|---|---|---|
| AO-E | avg | exact | 5 | +105.6% [+99.4%, +111.8%] | +111.1% | +20.4% | 10.0 |
| AO-E | map | exact | 5 | +1.6% [+1.3%, +1.9%] | +1.9% | +2.0% | 3.3 |
| AO-E | siw | exact | 5 | +1.9% [+1.3%, +2.6%] | +2.7% | +2.1% | 3.3 |
| AO-E-noise2 | siw | exact | 5 | +1.7% [+1.2%, +2.2%] | +2.4% | +1.1% | 5.4 |
| AO-U | avg | exact | 5 | +100.5% [+74.8%, +126.2%] | +122.9% | +31.0% | 6.4 |
| AO-U | map | exact | 5 | +14.0% [+13.2%, +14.8%] | +14.8% | +2.5% | 3.1 |
| AO-U | siw | exact | 5 | +2.7% [+1.8%, +3.6%] | +3.5% | +2.5% | 3.1 |
| AS-E | avg | exact | 3 | +1.7% [-0.4%, +3.7%] | +2.6% | +2.5% | 18.8 |
| AS-E | map | exact | 3 | +2.2% [+0.9%, +3.4%] | +2.7% | +2.6% | 18.4 |
| AS-E | siw | exact | 3 | +2.3% [-1.6%, +6.3%] | +4.1% | +2.9% | 18.2 |
| AS-U | avg | exact | 3 | +2.0% [-0.3%, +4.2%] | +2.9% | +3.0% | 14.4 |
| AS-U | map | exact | 3 | +2.4% [-0.3%, +5.1%] | +3.6% | +2.7% | 14.2 |
| AS-U | siw | exact | 3 | +1.8% [+0.5%, +3.1%] | +2.4% | +3.2% | 13.2 |
| XO-E | avg | exact | 5 | +2.7% [+2.0%, +3.4%] | +3.7% | +5.3% | 5.3 |
| XO-E | map | exact | 5 | +3.5% [+2.5%, +4.6%] | +4.4% | +5.0% | 5.3 |
| XO-E | siw | exact | 5 | +2.8% [+2.5%, +3.1%] | +3.2% | +5.5% | 5.3 |
| XO-U | avg | exact | 5 | +6.6% [+4.2%, +9.0%] | +8.8% | +11.0% | 4.2 |
| XO-U | map | exact | 5 | +6.0% [+3.9%, +8.0%] | +7.8% | +11.4% | 4.2 |
| XO-U | siw | exact | 5 | +5.7% [+3.1%, +8.4%] | +8.7% | +8.9% | 4.2 |
| XS-E | avg | exact | 3 | +3.4% [+1.8%, +5.0%] | +4.0% | +5.6% | 7.3 |
| XS-E | map | exact | 3 | +2.6% [+1.9%, +3.3%] | +2.9% | +6.5% | 7.3 |
| XS-E | siw | exact | 3 | +3.1% [+0.7%, +5.4%] | +4.1% | +4.9% | 7.3 |
| XS-U | avg | exact | 3 | +6.4% [+2.8%, +10.0%] | +7.8% | +13.5% | 7.3 |
| XS-U | map | exact | 3 | +7.4% [-0.4%, +15.2%] | +11.0% | +14.3% | 7.3 |
| XS-U | siw | exact | 3 | +9.1% [-2.8%, +21.1%] | +14.6% | +15.8% | 7.3 |
