# I2 (A2) diagnosis with ideal libraries

SIW information weight chosen on development worlds: constant λ = 1.0 (worst development REC +2.3%); dimensionless κ = 1.0 (worst +2.2%). Primary form: **kappa**.

**Pre-registered success criterion:** at least 7 of the 8 worlds pass all of their clauses, and the global clause holds. Result: **7/8 worlds pass all clauses; global clause holds** -> **SUCCESS**.

## Percent above the Bayes-optimal cost (REC), mean [95% interval]

| Rule | AO-E | AO-U | XO-E | XO-U | XS-E | XS-U | AS-E | AS-U |
|---|---|---|---|---|---|---|---|---|
| No control | +234.2% [+230.6%, +237.9%] | +305.7% [+299.2%, +312.1%] | +2633.2% [+2608.3%, +2658.1%] | +4529.4% [+4450.9%, +4607.9%] | +7532.6% [+7428.4%, +7636.9%] | +14743.3% [+14475.8%, +15010.8%] | +430.7% [+422.7%, +438.6%] | +506.4% [+494.3%, +518.4%] |
| Averaging | +234.2% [+230.6%, +237.9%] | +197.0% [+191.3%, +202.7%] | +0.0% [+0.0%, +0.1%] | +3.2% [+3.1%, +3.4%] | -0.1% [-0.1%, -0.1%] | +2.3% [+2.2%, +2.4%] | +0.0% [+0.0%, +0.0%] | +1.6% [+1.5%, +1.7%] |
| Stakes weighting | +234.2% [+230.6%, +237.9%] | +101.3% [+98.3%, +104.3%] | +0.0% [+0.0%, +0.1%] | +0.1% [+0.1%, +0.1%] | -0.1% [-0.1%, -0.1%] | -0.0% [-0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] | +0.1% [+0.1%, +0.1%] |
| QMDP | +234.2% [+230.6%, +237.9%] | +44.3% [+43.0%, +45.6%] | -0.1% [-0.1%, -0.0%] | -0.0% [-0.0%, +0.0%] | -0.1% [-0.1%, -0.1%] | -0.1% [-0.1%, -0.0%] | -0.0% [-0.1%, -0.0%] | -0.0% [-0.1%, -0.0%] |
| Most likely regime (MAP) | +1.5% [+1.0%, +1.9%] | +14.4% [+13.6%, +15.2%] | +3.4% [+3.3%, +3.5%] | +7.7% [+7.5%, +8.0%] | +2.3% [+2.2%, +2.4%] | +5.7% [+5.5%, +5.8%] | +1.7% [+1.6%, +1.7%] | +4.9% [+4.7%, +5.0%] |
| Thompson | +18.2% [+17.6%, +18.9%] | +29.6% [+28.5%, +30.6%] | +12.2% [+12.0%, +12.4%] | +16.7% [+16.4%, +17.1%] | +7.2% [+7.1%, +7.3%] | +10.7% [+10.5%, +11.0%] | +2.9% [+2.9%, +3.0%] | +5.6% [+5.4%, +5.8%] |
| SIW (primary) | +1.8% [+1.4%, +2.3%] | +2.8% [+2.4%, +3.1%] | +0.0% [+0.0%, +0.1%] | +0.1% [+0.1%, +0.1%] | -0.1% [-0.1%, -0.1%] | -0.0% [-0.0%, +0.0%] | +0.0% [-0.0%, +0.0%] | +0.1% [+0.1%, +0.1%] |
| Belief-space library, 18 cases | +109.4% [+106.9%, +111.8%] | +73.8% [+71.4%, +76.1%] | +4.3% [+4.2%, +4.4%] | +17.4% [+17.0%, +17.8%] | +8.1% [+7.9%, +8.3%] | +57.5% [+56.3%, +58.6%] | +3.8% [+3.6%, +3.9%] | +13.9% [+13.5%, +14.2%] |
| Belief-space library, 60 cases | +10.5% [+9.8%, +11.1%] | +52.9% [+51.4%, +54.5%] | +1.7% [+1.6%, +1.7%] | +2.1% [+2.0%, +2.2%] | +1.1% [+1.0%, +1.1%] | +2.1% [+2.0%, +2.2%] | +1.6% [+1.6%, +1.7%] | +2.7% [+2.6%, +2.9%] |

## Prediction checks

| World | Clause | Pass | Detail |
|---|---|---|---|
| XS-E | REC <= 5% for avg, stakes, qmdp, siw | ✓ | avg -0.1%, stakes -0.1%, qmdp -0.1%, siw -0.1% |
| XS-E | map costlier than avg | ✓ | difference +0.0429 ± 0.0008 (needs > 2 s.e.) |
| XO-E | REC <= 5% for avg, stakes, qmdp, siw | ✓ | avg +0.0%, stakes +0.0%, qmdp -0.1%, siw +0.0% |
| XO-E | map costlier than avg | ✓ | difference +0.1120 ± 0.0021 (needs > 2 s.e.) |
| XS-U | stakes cheaper than avg | ✓ | difference +0.0936 ± 0.0015 (needs > 2 s.e.) |
| XS-U | siw cheaper than avg | ✓ | difference +0.0936 ± 0.0015 (needs > 2 s.e.) |
| XS-U | map has the largest cost among avg, stakes, qmdp, map, siw | ✓ | avg 4.100, stakes 4.007, qmdp 4.005, map 4.234, siw 4.007 |
| XO-U | stakes cheaper than avg | ✓ | difference +0.1847 ± 0.0031 (needs > 2 s.e.) |
| XO-U | siw cheaper than avg | ✓ | difference +0.1847 ± 0.0031 (needs > 2 s.e.) |
| XO-U | map has the largest cost among avg, stakes, qmdp, map, siw | ✓ | avg 6.077, stakes 5.892, qmdp 5.886, map 6.343, siw 5.892 |
| AO-E | REC >= 50% for avg, stakes, qmdp | ✓ | avg +234.2%, stakes +234.2%, qmdp +234.2% |
| AO-E | REC <= 10% for map, siw | ✓ | map +1.5%, siw +1.8% |
| AO-E | thompson cheaper than avg | ✓ | difference +22.4063 ± 0.1902 (needs > 2 s.e.) |
| AO-E | thompson costlier than map | ✓ | difference +1.7383 ± 0.0362 (needs > 2 s.e.) |
| AO-U | REC >= 50% for avg | ✓ | avg +197.0% |
| AO-U | REC <= 10% for map, siw | ✗ | map +14.4%, siw +2.8% |
| AO-U | thompson cheaper than avg | ✓ | difference +44.2784 ± 0.7250 (needs > 2 s.e.) |
| AS-E | REC <= 5% for avg, stakes, qmdp, map, siw | ✓ | avg +0.0%, stakes +0.0%, qmdp -0.0%, map +1.7%, siw +0.0% |
| AS-U | REC <= 5% for avg, stakes, qmdp, map, siw | ✓ | avg +1.6%, stakes +0.1%, qmdp -0.0%, map +4.9%, siw +0.1% |
| ALL | siw REC <= 10% in every world | ✓ | XS-E -0.1%, XO-E +0.0%, XS-U -0.0%, XO-U +0.1%, AO-E +1.8%, AO-U +2.8%, AS-E +0.0%, AS-U +0.1% |

## Robustness sweeps (REC vs the base-grid Bayes agent of each variant)

| World | Variant | Averaging | Stakes | MAP | SIW |
|---|---|---|---|---|---|
| AO-E | noise0.5 | +256.4% | +256.4% | +4.7% | +1.9% |
| AO-E | noise2.0 | +146.0% | +146.0% | +1.0% | +146.0% |
| AO-E | persist0.9 | +117.0% | +117.0% | +2.5% | +3.2% |
| AO-E | persist0.95 | +170.8% | +170.8% | +2.4% | +2.5% |
| AO-E | persist0.98 | +234.8% | +234.8% | +1.7% | +2.1% |
| AO-E | persist0.995 | +302.0% | +302.0% | +1.1% | +1.7% |
| AO-E | start0.7 | +176.5% | +176.5% | +1.5% | +1.5% |
| AO-E | start0.95 | +153.0% | +153.0% | +1.3% | +1.3% |
| XO-U | noise0.5 | +2.0% | -0.2% | +6.1% | -0.2% |
| XO-U | noise2.0 | +4.1% | +0.6% | +6.5% | +0.6% |
| XO-U | persist0.9 | +8.6% | +0.1% | +18.9% | +0.1% |
| XO-U | persist0.95 | +5.8% | +0.1% | +13.4% | +0.1% |
| XO-U | persist0.98 | +3.1% | -0.0% | +6.6% | -0.0% |
| XO-U | persist0.995 | +1.3% | -0.0% | +2.5% | -0.0% |
| XO-U | start0.7 | +3.8% | +0.1% | +8.3% | +0.1% |
| XO-U | start0.95 | +4.9% | +0.3% | +9.9% | +0.3% |

Development worlds (used only to choose SIW's weight):

- dev_E1-S: avg +252.7%, stakes +252.7%, qmdp +252.7%, map +3.5%, thompson +18.5%, siw +2.2%, gbel18 +86.0%, gbel60 +8.0%
- dev_E1-A: avg +147.7%, stakes +130.4%, qmdp +72.0%, map +1.2%, thompson +19.4%, siw +2.2%, gbel18 +100.8%, gbel60 +13.7%
- dev_E1-M: avg +0.0%, stakes +0.0%, qmdp -0.0%, map +0.4%, thompson +1.0%, siw -0.0%, gbel18 +1.9%, gbel60 +1.3%
