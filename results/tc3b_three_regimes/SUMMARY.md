# TC3b: three regimes with the turn-off-pair information weight (nu chosen on development worlds)

**Chosen on development worlds:** nu = 4 (kappa = nu x kappa_crit over pairs that can turn off).

**Pre-registered (fresh worlds):** 1/3 checks hold.

| Check | Pass | Detail |
|---|---|---|
| siw_within_5pct_fresh_worlds | ✗ | Ta +0.3%, Tb +7.2%, Tc +2.4%, Td +1.9% |
| map_trapped_by_inert_regime | ✓ | Ta: MAP +33.0% vs SIW +0.3%, Tb: MAP +87.0% vs SIW +7.2% (needs a 5-point gap) |
| averaging_trapped_mirror_plus_inert | ✗ | Ta +46% (needs >= +50%) |

Development REC of SIW by nu (rows: worlds)

```
nu     1.0   2.0   4.0   8.0   12.0
world                              
D1      3.1   1.0   0.8   1.0   1.1
D2      8.3   2.5   1.4   1.6   1.7
D3      6.7   2.2   2.7   3.8   4.8
D4      9.7   2.1   2.0   2.0   2.2
```

REC by rule (fresh test worlds first; TC3's worlds were seen by an exploratory sweep)

```
rule     avg    map   none  siw  stakes
world                                  
Ta      46.0   33.0   46.0  0.3    46.0
Tb      88.7   87.0  117.1  7.2    68.1
Tc      82.1    3.3  296.6  2.4   102.5
Td     154.0    2.2  219.5  1.9   143.6
M3-E    91.6   66.0   91.6  0.9    91.6
M3-U   169.2  141.1  190.6  0.8    65.2
G3-E   114.6    2.6  280.8  3.2    89.8
G3-U   129.1    5.1  305.8  3.8   110.1
```
