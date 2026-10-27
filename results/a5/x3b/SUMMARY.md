# X3b: stakes asymmetry x identification speed on HalfCheetah (X3's libraries, frozen)

**Pre-registered (sigma 10):** 4/4 checks hold.

| Check | Pass | Detail |
|---|---|---|
| slow_siw_beats_map_at_lambda_8 | ✓ | sigma 10, lambda 8: SIW minus MAP +689 [+518, +860] |
| slow_advantage_over_map_grows_with_lambda | ✓ | sigma 10: 1: +75 -> 2: +109 -> 4: +245 -> 8: +689 |
| slow_stakes_term_is_the_cause | ✓ | sigma 10, lambda 8: SIW minus SIW with equal stakes +585 [+478, +693] |
| slow_siw_beats_avg_at_lambda_8 | ✓ | sigma 10, lambda 8: SIW minus averaging +647 [+523, +771] |

Mean return per 1000-step episode over 10 seeds (SIW averaged over 3 velocity-model refits, lambda > 1 averaged over which direction is costly) and differences with 95% t-intervals; positive = SIW better.

| sigma | lambda | Oracle | SIW | MAP | Cost-sensitive MAP | Averaging | SIW minus MAP | SIW minus cost-sensitive MAP | SIW minus averaging | SIW minus stakes blend | SIW minus SIW (equal stakes) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 3319 | 3256 | 3047 | 3047 | 3201 | +208 [+78, +339] | +208 [+78, +339] | +55 [-56, +166] | +131 [+31, +230] | +0 [+0, +0] |
| 1 | 2 | 3124 | 3034 | 2852 | 2905 | 3004 | +182 [+51, +313] | +130 [+29, +231] | +31 [-88, +149] | +40 [-75, +156] | -17 [-86, +53] |
| 1 | 4 | 2733 | 2658 | 2462 | 2580 | 2610 | +196 [+66, +326] | +79 [-10, +167] | +49 [-51, +148] | +133 [+40, +226] | +16 [-46, +79] |
| 1 | 8 | 1953 | 1863 | 1682 | 1806 | 1821 | +180 [+73, +288] | +57 [-20, +134] | +41 [-35, +117] | +59 [-29, +147] | +39 [-18, +95] |
| 10 | 1 | 3319 | 2646 | 2571 | 2571 | 2545 | +75 [-141, +291] | +75 [-141, +291] | +101 [+21, +181] | +86 [+44, +127] | +0 [+0, +0] |
| 10 | 2 | 3124 | 2436 | 2327 | 2386 | 2311 | +109 [-109, +327] | +51 [-149, +250] | +125 [+38, +212] | -18 [-73, +38] | +30 [-4, +64] |
| 10 | 4 | 2733 | 2086 | 1841 | 1985 | 1844 | +245 [+41, +449] | +101 [-50, +252] | +242 [+158, +325] | +50 [+4, +96] | +158 [+106, +209] |
| 10 | 8 | 1953 | 1558 | 869 | 1303 | 911 | +689 [+518, +860] | +254 [+167, +342] | +647 [+523, +771] | +5 [-31, +40] | +585 [+478, +693] |

SIW's spread over velocity-model refits in the symmetric worlds, per seed (min, mean, max): sigma 1 seed 110: 2650, 2836, 2943; sigma 1 seed 111: 3399, 3477, 3570; sigma 1 seed 112: 2879, 3021, 3138; sigma 1 seed 113: 2712, 2888, 3019; sigma 1 seed 114: 2895, 3203, 3450; sigma 1 seed 115: 3233, 3296, 3348; sigma 1 seed 116: 2906, 2986, 3045; sigma 1 seed 117: 2769, 3117, 3586; sigma 1 seed 118: 4315, 4339, 4373; sigma 1 seed 119: 3178, 3393, 3711; sigma 10 seed 110: 2427, 2460, 2500; sigma 10 seed 111: 2700, 2853, 2945; sigma 10 seed 112: 2137, 2242, 2370; sigma 10 seed 113: 2156, 2279, 2423; sigma 10 seed 114: 2757, 2789, 2824; sigma 10 seed 115: 2587, 2642, 2725; sigma 10 seed 116: 2454, 2526, 2611; sigma 10 seed 117: 2603, 2742, 2931; sigma 10 seed 118: 3240, 3258, 3275; sigma 10 seed 119: 2482, 2665, 2765

Kappa chosen per refit (rows: sigma, seed):

```
refit         0    1    2
sigma seed               
1.0   110   4.0  8.0  4.0
      111   8.0  4.0  4.0
      112   8.0  1.0  1.0
      113   8.0  8.0  4.0
      114   2.0  2.0  2.0
      115   4.0  8.0  4.0
      116   1.0  2.0  8.0
      117   4.0  8.0  8.0
      118   1.0  2.0  0.5
      119   0.5  2.0  4.0
10.0  110   4.0  1.0  4.0
      111   4.0  4.0  1.0
      112   8.0  4.0  8.0
      113   8.0  8.0  1.0
      114   4.0  4.0  1.0
      115   2.0  8.0  2.0
      116   2.0  0.5  2.0
      117   8.0  8.0  2.0
      118   1.0  2.0  8.0
      119   8.0  0.5  0.5
```
