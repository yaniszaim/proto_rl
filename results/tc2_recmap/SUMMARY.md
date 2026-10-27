# TC2: excess cost over identification speed x stakes ratio (ideal libraries, exact Bayes)

**Pre-registered:** 2/4 checks hold.

| Check | Pass | Detail |
|---|---|---|
| siw_within_5pct_everywhere | ✗ | SIW REC max +6.1% over the 16 worlds (needs <= +5%) |
| map_loss_grows_with_stakes | ✓ | MAP's REC rises with the stakes ratio (Spearman >= 0.8) at 4 of 4 noise levels (needs >= 3) |
| map_loss_grows_with_slower_identification | ✗ | at stakes ratio 10, Spearman(sigma, MAP REC) = -0.80 (needs >= 0.8) |
| siw_advantage_largest_when_slow_and_unequal | ✓ | MAP minus SIW: +18.0 points at (sigma 0.75, ratio 10) vs +3.0 at (0.125, 1) (needs a difference >= 5 points) |

REC of siw (rows: noise sigma; columns: stakes ratio)

```
stakes_ratio  1.00000   2.00000   5.22449   10.00000
sigma                                               
0.125              1.7       1.7       3.8       6.1
0.250              1.7       1.6       1.7       2.4
0.500              1.1       1.1       0.8       1.1
0.750              0.8       0.6       0.4       1.3
```

REC of map (rows: noise sigma; columns: stakes ratio)

```
stakes_ratio  1.00000   2.00000   5.22449   10.00000
sigma                                               
0.125              4.7      13.9      30.5      41.4
0.250              1.6       5.2      14.2      21.0
0.500              1.0       3.3      11.4      17.8
0.750              0.6       3.0      11.8      19.3
```

REC of avg (rows: noise sigma; columns: stakes ratio)

```
stakes_ratio  1.00000   2.00000   5.22449   10.00000
sigma                                               
0.125            256.4     128.2     138.5     151.7
0.250            234.8     189.2     196.5     209.4
0.500            146.0     152.7     173.6     190.1
0.750             83.2      88.5     105.3     119.7
```

REC of stakes (rows: noise sigma; columns: stakes ratio)

```
stakes_ratio  1.00000   2.00000   5.22449   10.00000
sigma                                               
0.125            256.4      64.4      46.9      37.6
0.250            234.8     141.8     101.0      82.0
0.500            146.0     126.0      89.4      67.3
0.750             83.2      74.0      52.1      38.9
```

![REC map](rec_map.png)
