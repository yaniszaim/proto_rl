# TC3c: three regimes, separate information-weight scales for turn-offs and inert regimes

**Chosen on development worlds:** nu_t = 8, nu_s = 1 (kappa = max(nu_t kappa_opp, nu_s kappa_inert)).

**Pre-registered (fresh worlds):** 2/3 checks hold.

| Check | Pass | Detail |
|---|---|---|
| siw_within_5pct_fresh_worlds | ✗ | Te +0.7%, Tf +1.0%, Tg +1.5%, Th +5.4% |
| new_rule_beats_tc3b_rule_weak_inert | ✓ | Te: TC3b rule +3.5% vs new +0.7%, Th: TC3b rule +29.5% vs new +5.4% (needs a 2-point gap) |
| map_trapped_by_inert_regime | ✓ | Te: MAP +40.2% vs SIW +0.7%, Tf: MAP +82.7% vs SIW +1.0%, Th: MAP +57.4% vs SIW +5.4% (needs a 5-point gap) |

Development: worst-case and mean REC by (nu_t, nu_s)

```
           max  mean
nu_t nu_s           
2.0  0.5   7.9   4.5
     1.0   4.4   2.5
     2.0   9.3   2.8
4.0  0.5   6.1   3.8
     1.0   4.4   2.4
     2.0   9.3   2.7
8.0  0.5   6.1   2.6
     1.0   4.4   2.3
     2.0   9.3   2.9
```

Development REC of SIW at the chosen multipliers

```
          kappa  rec
world               
D1     2.040816  1.6
D2     2.040816  1.6
D3     3.305785  3.8
D4     7.840000  2.0
E1     3.125000  2.1
E2     1.562500  1.7
E3     2.366864  1.2
E4     4.500000  4.4
```

REC by rule (fresh test worlds first; the others were seen before)

```
rule     avg    map   none  siw  siw_tc3b_rule  stakes
world                                                 
Te      49.0   40.2   54.3  0.7            3.5    37.5
Tf     104.7   82.7  107.2  1.0            0.5    82.0
Tg     144.8    2.1  255.3  1.5            1.2   148.6
Th      63.6   57.4   77.8  5.4           29.5    42.5
M3-E    91.6   66.0   91.6  1.2            0.9    91.6
M3-U   169.2  141.1  190.6  1.6            0.8    65.2
G3-E   114.6    2.6  280.8  4.5            3.2    89.8
G3-U   129.1    5.1  305.8  4.2            3.8   110.1
Ta      46.0   33.0   46.0  0.5            0.3    46.0
Tb      88.7   87.0  117.1  2.6            7.2    68.1
Tc      82.1    3.3  296.6  3.8            2.4   102.5
Td     154.0    2.2  219.5  2.2            1.9   143.6
```
