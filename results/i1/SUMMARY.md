# I1 answer key

Discounted cost on the shared evaluation tape (lower is better), mean ± s.e.

| Cell | Regime revealed | Directions | Stakes | σ | Calibration | No control | Oracle (regime known) | Bayes (regime hidden) | Bayes vs oracle | Detection delay | Grid check |
|---|---|---|---|---|---|---|---|---|---|---|---|
| AS-E | action-dependent | same | equal | 0.100 | boundary | 14.204 | 2.601 ± 0.016 | 2.679 ± 0.016 | +3.0% | 19.3 | 0.51% |
| AS-U | action-dependent | same | unequal | 0.100 | boundary | 59.215 | 9.500 ± 0.086 | 9.768 ± 0.086 | +2.8% | 14.3 | 0.23% |
| AO-E | action-dependent | opposite | equal | 0.250 | calibrated | 34.671 | 7.009 ± 0.014 | 10.357 ± 0.041 | +47.8% | 3.2 | 0.10% |
| AO-U | action-dependent | opposite | unequal | 0.250 | calibrated | 107.274 | 19.132 ± 0.108 | 26.490 ± 0.144 | +38.5% | 3.1 | 0.02% |
| XS-E | exogenous | same | equal | 0.100 | calibrated | 137.625 | 1.670 ± 0.005 | 1.805 ± 0.005 | +8.1% | 7.3 | 0.32% |
| XS-U | exogenous | same | unequal | 0.100 | calibrated | 594.723 | 3.756 ± 0.024 | 4.012 ± 0.024 | +6.8% | 7.3 | 0.21% |
| XO-E | exogenous | opposite | equal | 0.150 | calibrated | 91.399 | 2.939 ± 0.006 | 3.346 ± 0.007 | +13.8% | 5.3 | 0.13% |
| XO-U | exogenous | opposite | unequal | 0.125 | calibrated | 272.523 | 5.261 ± 0.029 | 5.892 ± 0.028 | +12.0% | 4.2 | 0.09% |
| dev_E1-S | dev | dev | dev | 0.150 | fixed (development cell) | 13.612 | 2.575 ± 0.005 | 3.877 ± 0.016 | +50.5% | 3.2 | 0.30% |
| dev_E1-A | dev | dev | dev | 0.300 | fixed (development cell) | 49.147 | 12.028 ± 0.036 | 18.463 ± 0.091 | +53.5% | 4.2 | 0.03% |
| dev_E1-M | dev | dev | dev | 0.150 | fixed (development cell) | 13.612 | 3.278 ± 0.011 | 3.311 ± 0.011 | +1.0% | 16.9 | 0.40% |

Checks:
- Oracle validation: clipped Riccati minus constrained DP (paired, same tape): AS-E -0.0001±0.0000, AS-U -0.0003±0.0001, AO-E +0.0002±0.0001, AO-U +0.0001±0.0003, XS-E -0.0001±0.0000, XS-U -0.0001±0.0001, XO-E -0.0002±0.0000, XO-U -0.0004±0.0001, dev_E1-S -0.0001±0.0000, dev_E1-A +0.0072±0.0009, dev_E1-M -0.0000±0.0000
- Bayes accuracy: refined-grid minus base-grid cost (paired): AS-E -0.0019±0.0003, AS-U -0.0024±0.0010, AO-E +0.0160±0.0185, AO-U -0.0458±0.0253, XS-E -0.0022±0.0002, XS-U -0.0053±0.0006, XO-E -0.0017±0.0003, XO-U -0.0056±0.0007, dev_E1-S -0.0174±0.0086, dev_E1-A +0.0041±0.0168, dev_E1-M -0.0014±0.0002
