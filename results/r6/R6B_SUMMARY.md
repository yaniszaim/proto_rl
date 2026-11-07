# R6b: the frozen R5c forecaster in the lost-sales benchmark with lead times (600 M5 series)

Cost reduction of R6b relative to each baseline (positive = R6b cheaper); 95% interval: bootstrap over series. `ours` = R6's Poisson-HMM forecaster.

| L | p | Baseline | Cost reduction | 95% interval | Series better |
|---|---|---|---|---|---|
| 2 | 9 | mw (best forecaster) | -10.5% | [-11.8%, -9.1%] | 124/600 |
| 2 | 9 | es | -8.3% | [-10.2%, -6.5%] | 158/600 |
| 2 | 9 | saa | +4.2% | [+2.4%, +6.0%] | 335/600 |
| 2 | 9 | ours | -3.0% | [-5.1%, -0.7%] | 226/600 |
| 2 | 9 | hdpo | -3.5% | [-5.3%, -1.7%] | 214/600 |
| 2 | 9 | base_stock | +10.6% | [+8.4%, +12.8%] | 364/600 |
| 2 | 9 | capped_base_stock | +11.4% | [+9.1%, +13.7%] | 361/600 |

**Primary (L = 2, p = 9, vs KM moving window):** -10.5% [-11.8%, -9.1%]. R6b-P (lower bound above -2%): not met.

Means over series and the settings run:

```
            cost   fill  zero_days
method                            
es      5316.650  0.790      0.044
hdpo    5560.366  0.846      0.027
mw      5211.252  0.885      0.023
ours    5592.240  0.844      0.023
r6b     5757.580  0.929      0.014
```
