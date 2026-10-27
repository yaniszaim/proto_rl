# P14 check: SIW with libraries learned with error (AO-E and AO-U without an action bound)

**Pre-registered:** 2/2 checks hold.

| Check | Pass | Detail |
|---|---|---|
| step_inequality_holds | ✓ | AO-E eps 0: -6.8e-14, AO-E eps 0.05: -2.6e-05, AO-E eps 0.1: -9.9e-05, AO-E eps 0.2: -3.8e-04, AO-E eps 0.4: -1.6e-03, AO-U eps 0: -1.5e-13, AO-U eps 0.05: -2.8e-05, AO-U eps 0.1: -1.2e-04, AO-U eps 0.2: -4.1e-04, AO-U eps 0.4: -1.8e-03 (largest L - bound over all steps; needs <= 0) |
| excess_within_summed_bound | ✓ | AO-E eps 0: 2.99 <= 5.41, AO-E eps 0.05: 3.01 <= 6.00, AO-E eps 0.1: 3.08 <= 6.68, AO-E eps 0.2: 3.36 <= 8.34, AO-E eps 0.4: 4.46 <= 12.88, AO-U eps 0: 7.03 <= 9.51, AO-U eps 0.05: 7.10 <= 10.46, AO-U eps 0.1: 7.28 <= 11.62, AO-U eps 0.2: 7.91 <= 14.54, AO-U eps 0.4: 10.32 <= 22.91 |

Exploratory: excess non-decreasing in eps (within 3 SE): True

```
world  eps  excess  excess_se   bound  worst_step_violation
 AO-E 0.00  2.9862     0.0112  5.4089               -0.0000
 AO-E 0.05  3.0133     0.0113  5.9981               -0.0000
 AO-E 0.10  3.0814     0.0113  6.6809               -0.0001
 AO-E 0.20  3.3555     0.0113  8.3419               -0.0004
 AO-E 0.40  4.4599     0.0114 12.8814               -0.0016
 AO-U 0.00  7.0339     0.0365  9.5109               -0.0000
 AO-U 0.05  7.1037     0.0367 10.4592               -0.0000
 AO-U 0.10  7.2822     0.0364 11.6235               -0.0001
 AO-U 0.20  7.9056     0.0348 14.5436               -0.0004
 AO-U 0.40 10.3184     0.0296 22.9125               -0.0018
```
