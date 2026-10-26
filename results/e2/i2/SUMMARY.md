# I2 (A2) diagnosis with ideal libraries

SIW information weight chosen on development worlds: constant λ = 1.0 (worst development REC +2.3%); dimensionless κ = 1.0 (worst +2.2%). Primary form: **kappa**.

**Pre-registered success criterion:** at least 7 of the 8 worlds pass all of their clauses, and the global clause holds. Result: **7/8 worlds pass all clauses; global clause holds** -> **SUCCESS**.

## Percent above the Bayes-optimal cost (REC), mean [95% interval]

| Rule | AO-E | AO-U | XO-E | XO-U | XS-E | XS-U | AS-E | AS-U |
|---|---|---|---|---|---|---|---|---|
| No control | +239.3% [+235.5%, +243.0%] | +308.3% [+301.9%, +314.8%] | +2656.1% [+2630.7%, +2681.6%] | +4545.2% [+4466.6%, +4623.9%] | +7559.6% [+7456.1%, +7663.2%] | +14761.5% [+14495.3%, +15027.8%] | +433.8% [+425.8%, +441.8%] | +509.2% [+497.1%, +521.3%] |
| Averaging | +239.3% [+235.5%, +243.0%] | +200.4% [+194.8%, +206.0%] | +0.1% [+0.0%, +0.1%] | +3.3% [+3.1%, +3.4%] | -0.1% [-0.1%, -0.1%] | +2.4% [+2.3%, +2.5%] | +0.0% [+0.0%, +0.0%] | +1.5% [+1.5%, +1.6%] |
| Stakes weighting | +239.3% [+235.5%, +243.0%] | +102.1% [+99.1%, +105.1%] | +0.1% [+0.0%, +0.1%] | +0.1% [+0.0%, +0.1%] | -0.1% [-0.1%, -0.1%] | -0.0% [-0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] | +0.1% [+0.1%, +0.1%] |
| QMDP | +239.3% [+235.5%, +243.0%] | +44.7% [+43.4%, +46.0%] | -0.0% [-0.1%, -0.0%] | -0.0% [-0.0%, -0.0%] | -0.1% [-0.1%, -0.1%] | -0.0% [-0.1%, -0.0%] | -0.0% [-0.1%, -0.0%] | -0.0% [-0.0%, -0.0%] |
| Most likely regime (MAP) | +1.7% [+1.3%, +2.1%] | +14.6% [+13.8%, +15.5%] | +3.3% [+3.2%, +3.4%] | +7.7% [+7.5%, +8.0%] | +2.4% [+2.3%, +2.5%] | +5.8% [+5.7%, +6.0%] | +1.7% [+1.6%, +1.7%] | +4.8% [+4.6%, +4.9%] |
| Thompson | +18.0% [+17.3%, +18.7%] | +28.8% [+27.7%, +29.8%] | +12.0% [+11.8%, +12.2%] | +16.6% [+16.2%, +16.9%] | +7.4% [+7.2%, +7.5%] | +10.9% [+10.6%, +11.1%] | +2.8% [+2.7%, +2.9%] | +5.3% [+5.2%, +5.5%] |
| SIW (primary) | +2.0% [+1.5%, +2.4%] | +2.6% [+2.2%, +3.0%] | +0.1% [+0.0%, +0.1%] | +0.1% [+0.0%, +0.1%] | -0.1% [-0.1%, -0.1%] | -0.0% [-0.0%, +0.0%] | +0.0% [-0.0%, +0.0%] | +0.1% [+0.1%, +0.1%] |
| Belief-space library, 18 cases | +110.7% [+108.3%, +113.1%] | +73.9% [+71.7%, +76.1%] | +4.4% [+4.3%, +4.5%] | +17.5% [+17.1%, +17.9%] | +8.0% [+7.7%, +8.2%] | +57.3% [+56.1%, +58.4%] | +3.8% [+3.6%, +3.9%] | +13.8% [+13.4%, +14.2%] |
| Belief-space library, 60 cases | +11.0% [+10.4%, +11.6%] | +54.3% [+52.8%, +55.9%] | +1.7% [+1.7%, +1.8%] | +2.1% [+2.0%, +2.2%] | +1.0% [+1.0%, +1.1%] | +2.0% [+1.9%, +2.1%] | +1.6% [+1.5%, +1.7%] | +2.7% [+2.5%, +2.8%] |

## Prediction checks

| World | Clause | Pass | Detail |
|---|---|---|---|
| XS-E | REC <= 5% for avg, stakes, qmdp, siw | ✓ | avg -0.1%, stakes -0.1%, qmdp -0.1%, siw -0.1% |
| XS-E | map costlier than avg | ✓ | difference +0.0444 ± 0.0008 (needs > 2 s.e.) |
| XO-E | REC <= 5% for avg, stakes, qmdp, siw | ✓ | avg +0.1%, stakes +0.1%, qmdp -0.0%, siw +0.1% |
| XO-E | map costlier than avg | ✓ | difference +0.1087 ± 0.0020 (needs > 2 s.e.) |
| XS-U | stakes cheaper than avg | ✓ | difference +0.0950 ± 0.0015 (needs > 2 s.e.) |
| XS-U | siw cheaper than avg | ✓ | difference +0.0950 ± 0.0015 (needs > 2 s.e.) |
| XS-U | map has the largest cost among avg, stakes, qmdp, map, siw | ✓ | avg 4.083, stakes 3.988, qmdp 3.987, map 4.221, siw 3.988 |
| XO-U | stakes cheaper than avg | ✓ | difference +0.1878 ± 0.0032 (needs > 2 s.e.) |
| XO-U | siw cheaper than avg | ✓ | difference +0.1878 ± 0.0032 (needs > 2 s.e.) |
| XO-U | map has the largest cost among avg, stakes, qmdp, map, siw | ✓ | avg 6.079, stakes 5.891, qmdp 5.885, map 6.343, siw 5.891 |
| AO-E | REC >= 50% for avg, stakes, qmdp | ✓ | avg +239.3%, stakes +239.3%, qmdp +239.3% |
| AO-E | REC <= 10% for map, siw | ✓ | map +1.7%, siw +2.0% |
| AO-E | thompson cheaper than avg | ✓ | difference +22.7170 ± 0.1913 (needs > 2 s.e.) |
| AO-E | thompson costlier than map | ✓ | difference +1.6767 ± 0.0362 (needs > 2 s.e.) |
| AO-U | REC >= 50% for avg | ✓ | avg +200.4% |
| AO-U | REC <= 10% for map, siw | ✗ | map +14.6%, siw +2.6% |
| AO-U | thompson cheaper than avg | ✓ | difference +45.0968 ± 0.7101 (needs > 2 s.e.) |
| AS-E | REC <= 5% for avg, stakes, qmdp, map, siw | ✓ | avg +0.0%, stakes +0.0%, qmdp -0.0%, map +1.7%, siw +0.0% |
| AS-U | REC <= 5% for avg, stakes, qmdp, map, siw | ✓ | avg +1.5%, stakes +0.1%, qmdp -0.0%, map +4.8%, siw +0.1% |
| ALL | siw REC <= 10% in every world | ✓ | XS-E -0.1%, XO-E +0.1%, XS-U -0.0%, XO-U +0.1%, AO-E +2.0%, AO-U +2.6%, AS-E +0.0%, AS-U +0.1% |

## Robustness sweeps (REC vs the base-grid Bayes agent of each variant)

| World | Variant | Averaging | Stakes | MAP | SIW |
|---|---|---|---|---|---|
| AO-E | noise0.5 | +258.4% | +258.4% | +4.9% | +1.9% |
| AO-E | noise2.0 | +148.1% | +148.1% | +0.9% | +148.1% |
| AO-E | persist0.9 | +119.9% | +119.9% | +2.8% | +3.1% |
| AO-E | persist0.95 | +174.1% | +174.1% | +2.2% | +2.4% |
| AO-E | persist0.98 | +238.4% | +238.4% | +1.3% | +1.6% |
| AO-E | persist0.995 | +306.1% | +306.1% | +0.6% | +1.1% |
| AO-E | start0.7 | +178.6% | +178.6% | +1.3% | +1.2% |
| AO-E | start0.95 | +153.8% | +153.8% | +1.3% | +1.3% |
| XO-U | noise0.5 | +2.0% | -0.2% | +6.0% | -0.2% |
| XO-U | noise2.0 | +4.1% | +0.6% | +6.5% | +0.6% |
| XO-U | persist0.9 | +8.5% | +0.1% | +18.8% | +0.1% |
| XO-U | persist0.95 | +5.7% | +0.0% | +13.4% | +0.0% |
| XO-U | persist0.98 | +3.2% | +0.0% | +6.8% | +0.0% |
| XO-U | persist0.995 | +1.3% | -0.0% | +2.4% | -0.0% |
| XO-U | start0.7 | +3.8% | +0.1% | +8.4% | +0.1% |
| XO-U | start0.95 | +5.0% | +0.4% | +9.9% | +0.4% |

Development worlds (used only to choose SIW's weight):

- dev_E1-S: avg +257.2%, stakes +257.2%, qmdp +257.2%, map +4.3%, thompson +18.0%, siw +2.8%, gbel18 +88.0%, gbel60 +8.0%
- dev_E1-A: avg +152.3%, stakes +133.0%, qmdp +73.6%, map +1.6%, thompson +20.3%, siw +2.3%, gbel18 +102.9%, gbel60 +13.2%
- dev_E1-M: avg +0.0%, stakes +0.0%, qmdp -0.0%, map +0.4%, thompson +0.9%, siw +0.0%, gbel18 +1.9%, gbel60 +1.3%
