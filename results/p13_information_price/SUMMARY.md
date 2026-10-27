# P13 check: what SIW pays for information (AO-E and AO-U without an action bound)

**Pre-registered:** 3/3 checks hold.

| Check | Pass | Detail |
|---|---|---|
| decomposition_exact | ✓ | AO-E siw 0.5: +0.010 +- 0.027 (excess 2.98), AO-E siw 2: +0.036 +- 0.029 (excess 3.08), AO-E avg: -0.012 +- 0.042 (excess 27.89), AO-E map: +0.036 +- 0.030 (excess 3.17), AO-U siw 0.5: +0.119 +- 0.122 (excess 7.15), AO-U siw 2: +0.175 +- 0.122 (excess 6.48), AO-U avg: +0.202 +- 0.296 (excess 29.98), AO-U map: +0.168 +- 0.150 (excess 9.39) (needs |gap| <= 3 SE) |
| overhead_within_price | ✓ | AO-E lambda 0.5: max -8.3e-16, AO-E lambda 2: max -4.0e-13, AO-U lambda 0.5: max -8.2e-15, AO-U lambda 2: max -3.3e-14 (overhead minus lambda I, every step; needs <= 0) |
| information_within_entropy | ✓ | AO-E lambda 0.5: 12.64 of 20.20 nats, AO-E lambda 2: 12.79 of 20.20 nats, AO-U lambda 0.5: 12.68 of 20.20 nats, AO-U lambda 2: 13.41 of 20.20 nats |

```
world rule  lam  excess     pdl  identity_gap  identity_se    risk  J_oracle  overhead    info  budget  worst_overhead_minus_price  price_bound
 AO-E  siw  0.5  2.9795  2.9696        0.0099       0.0270  2.5313    6.8942    0.4383 12.6410 20.2029                        -0.0      10.1015
 AO-E  siw  2.0  3.0770  3.0406        0.0363       0.0287  2.3088    6.8942    0.7319 12.7859 20.2029                        -0.0      40.4059
 AO-E  avg  NaN 27.8903 27.9023       -0.0120       0.0421 27.9023    6.8942       NaN     NaN     NaN                         NaN          NaN
 AO-E  map  NaN  3.1703  3.1347        0.0357       0.0301  2.2920    6.8942       NaN     NaN     NaN                         NaN          NaN
 AO-U  siw  0.5  7.1479  7.0287        0.1192       0.1218  6.6208   18.5287    0.4079 12.6810 20.2029                        -0.0      10.1015
 AO-U  siw  2.0  6.4778  6.3023        0.1754       0.1217  5.1834   18.5287    1.1190 13.4124 20.2029                        -0.0      40.4059
 AO-U  avg  NaN 29.9767 29.7749        0.2018       0.2956 21.0962   18.5287       NaN     NaN     NaN                         NaN          NaN
 AO-U  map  NaN  9.3866  9.2184        0.1681       0.1502  4.8362   18.5287       NaN     NaN     NaN                         NaN          NaN
```
