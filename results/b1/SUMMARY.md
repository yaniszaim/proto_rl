# B1 (M1): SIW with learned libraries, regime hidden

Information weight kappa = nu x kappa_crit, nu chosen on development worlds: nu* = 12.0 (worst development REC +2.27%; by nu: 1.5: +64.8%, 2: +44.1%, 3: +24.3%, 4: +16.3%, 6: +7.9%, 8: +4.6%, 12: +2.3%).

**Success criterion (plan B1):** the first three predictions hold (the B1 success criterion of the plan) -> **NOT MET**.

| Prediction | Pass | Detail |
|---|---|---|
| siw_near_bayes | ✓ | AO-E +2.0% (upper +2.4%), AO-U +4.0% (upper +6.2%), XO-E +4.2% (upper +6.6%), XO-U +7.3% (upper +9.3%) |
| avg_fails_opposite | ✓ | AO-E +158.1%, AO-U +128.5% |
| map_loses_unequal | ✗ | AO-U MAP-SIW +12.2%, XO-U MAP-SIW +4.3%, XS-U MAP-SIW -5.1%, AS-U MAP-SIW +0.6% |
| siw_robust_noise | ✓ | AO-E noise x2: SIW +6.8% |
| siw_controls | ✗ | AS-E +1.1%, AS-U +1.4%, XS-E +20.0%, XS-U +79.5% |

## REC vs Bayes (mean over seeds [95% t-interval]; fidelity = each library alone vs the oracle)

| World | Rule | Stakes | Seeds | REC | Worst seed | Library fidelity | Detection delay |
|---|---|---|---|---|---|---|---|
| AO-E | siw | critic | 2 | +55.2% [-156.4%, +266.9%] | +71.9% | +8.0% | 4.2 |
| AO-E | avg | exact | 5 | +158.1% [+107.2%, +209.1%] | +201.3% | +8.0% | 17.2 |
| AO-E | map | exact | 5 | +2.0% [+1.7%, +2.4%] | +2.3% | +1.6% | 3.4 |
| AO-E | siw | exact | 5 | +2.0% [+1.5%, +2.4%] | +2.3% | +1.3% | 3.4 |
| AO-E-noise2 | siw | exact | 5 | +6.8% [+4.0%, +9.6%] | +10.7% | +5.1% | 5.9 |
| AO-U | siw | critic | 2 | +77.1% [-160.1%, +314.2%] | +95.7% | +24.2% | 4.4 |
| AO-U | avg | exact | 5 | +128.5% [+108.0%, +148.9%] | +145.0% | +35.6% | 8.4 |
| AO-U | map | exact | 5 | +16.3% [+14.9%, +17.6%] | +17.3% | +2.7% | 3.4 |
| AO-U | siw | exact | 5 | +4.0% [+1.9%, +6.2%] | +7.0% | +2.5% | 3.4 |
| AS-E | avg | exact | 3 | +0.8% [-0.1%, +1.7%] | +1.2% | +1.2% | 19.3 |
| AS-E | map | exact | 3 | +1.5% [-0.3%, +3.3%] | +2.2% | +2.1% | 18.9 |
| AS-E | siw | exact | 3 | +1.1% [+0.6%, +1.6%] | +1.3% | +1.7% | 18.6 |
| AS-U | avg | exact | 3 | +1.8% [+0.4%, +3.3%] | +2.5% | +3.4% | 15.1 |
| AS-U | map | exact | 3 | +2.0% [+0.1%, +3.9%] | +2.9% | +3.6% | 14.9 |
| AS-U | siw | exact | 3 | +1.4% [+0.4%, +2.4%] | +1.8% | +2.7% | 14.4 |
| XO-E | siw | critic | 2 | +23.5% [-124.9%, +172.0%] | +35.2% | +8.1% | 5.3 |
| XO-E | avg | exact | 5 | +4.2% [+1.8%, +6.6%] | +7.0% | +3.5% | 5.3 |
| XO-E | map | exact | 5 | +6.9% [+3.6%, +10.2%] | +11.2% | +5.6% | 5.3 |
| XO-E | siw | exact | 5 | +4.2% [+1.9%, +6.6%] | +6.8% | +3.5% | 5.3 |
| XO-U | siw | critic | 2 | +13.0% [-49.7%, +75.8%] | +18.0% | +6.5% | 4.2 |
| XO-U | avg | exact | 5 | +9.3% [+5.3%, +13.3%] | +14.5% | +10.1% | 4.2 |
| XO-U | map | exact | 5 | +11.6% [+9.9%, +13.3%] | +13.1% | +11.6% | 4.2 |
| XO-U | siw | exact | 5 | +7.3% [+5.3%, +9.3%] | +9.4% | +7.2% | 4.2 |
| XS-E | avg | exact | 3 | +20.3% [+4.6%, +35.9%] | +24.0% | +91.1% | 7.3 |
| XS-E | map | exact | 3 | +34.4% [+2.1%, +66.6%] | +42.4% | +53.6% | 7.3 |
| XS-E | siw | exact | 3 | +20.0% [+4.5%, +35.6%] | +24.0% | +99.1% | 7.3 |
| XS-U | avg | exact | 3 | +50.3% [+11.4%, +89.1%] | +59.8% | +276.6% | 7.3 |
| XS-U | map | exact | 3 | +74.4% [+14.5%, +134.3%] | +90.1% | +165.4% | 7.3 |
| XS-U | siw | exact | 3 | +79.5% [+22.4%, +136.6%] | +94.6% | +184.4% | 7.3 |
