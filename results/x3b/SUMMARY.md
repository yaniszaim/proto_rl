# X3b: stakes asymmetry x identification speed on HalfCheetah (X3's libraries, frozen)

**Pre-registered (sigma 10):** 4/4 checks hold.

| Check | Pass | Detail |
|---|---|---|
| slow_siw_beats_map_at_lambda_8 | ✓ | sigma 10, lambda 8: SIW minus MAP +866 [+585, +1148] |
| slow_advantage_over_map_grows_with_lambda | ✓ | sigma 10: 1: +6 -> 2: +108 -> 4: +377 -> 8: +866 |
| slow_stakes_term_is_the_cause | ✓ | sigma 10, lambda 8: SIW minus SIW with equal stakes +744 [+466, +1023] |
| slow_siw_beats_avg_at_lambda_8 | ✓ | sigma 10, lambda 8: SIW minus averaging +743 [+455, +1030] |

Mean return per 1000-step episode over 5 seeds (SIW averaged over 3 velocity-model refits, lambda > 1 averaged over which direction is costly) and differences with 95% t-intervals; positive = SIW better.

| sigma | lambda | Oracle | SIW | MAP | Cost-sensitive MAP | Averaging | SIW minus MAP | SIW minus cost-sensitive MAP | SIW minus averaging | SIW minus stakes blend | SIW minus SIW (equal stakes) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 3425 | 3341 | 2792 | 2792 | 3122 | +549 [+49, +1050] | +549 [+49, +1050] | +219 [+9, +429] | +233 [-32, +499] | +0 [+0, +0] |
| 1 | 2 | 3228 | 3122 | 2616 | 2849 | 2935 | +505 [+56, +955] | +273 [+60, +486] | +187 [-25, +399] | +162 [+77, +248] | -15 [-58, +29] |
| 1 | 4 | 2834 | 2701 | 2265 | 2496 | 2560 | +436 [+50, +822] | +205 [-36, +446] | +141 [-87, +369] | +143 [-31, +317] | -25 [-128, +78] |
| 1 | 8 | 2046 | 1915 | 1562 | 1754 | 1810 | +353 [+79, +627] | +161 [-46, +369] | +104 [-55, +264] | +104 [-55, +262] | +9 [-94, +112] |
| 10 | 1 | 3425 | 2273 | 2267 | 2267 | 2278 | +6 [-754, +766] | +6 [-754, +766] | -5 [-125, +115] | +23 [-11, +58] | +0 [+0, +0] |
| 10 | 2 | 3228 | 2156 | 2048 | 2333 | 2076 | +108 [-497, +713] | -177 [-690, +336] | +81 [-118, +279] | +72 [-38, +182] | +85 [-50, +220] |
| 10 | 4 | 2834 | 1990 | 1612 | 2019 | 1672 | +377 [-24, +778] | -29 [-165, +107] | +318 [-108, +744] | +40 [-184, +263] | +321 [-48, +691] |
| 10 | 8 | 2046 | 1607 | 740 | 1341 | 864 | +866 [+585, +1148] | +265 [+97, +434] | +743 [+455, +1030] | -1 [-99, +96] | +744 [+466, +1023] |

SIW's spread over velocity-model refits in the symmetric worlds, per seed (min, mean, max): sigma 1 seed 0: 4013, 4048, 4085; sigma 1 seed 1: 2792, 2944, 3056; sigma 1 seed 2: 2422, 2566, 2704; sigma 1 seed 3: 2939, 3001, 3086; sigma 1 seed 4: 4075, 4147, 4221; sigma 10 seed 0: 3129, 3159, 3190; sigma 10 seed 1: 2204, 2305, 2389; sigma 10 seed 2: 272, 522, 685; sigma 10 seed 3: 1977, 2046, 2082; sigma 10 seed 4: 3308, 3332, 3351

Kappa chosen per refit (rows: sigma, seed):

```
refit         0    1    2
sigma seed               
1.0   0     8.0  2.0  2.0
      1     4.0  8.0  4.0
      2     8.0  8.0  4.0
      3     2.0  8.0  8.0
      4     2.0  0.5  4.0
10.0  0     8.0  8.0  4.0
      1     8.0  1.0  8.0
      2     8.0  0.5  8.0
      3     8.0  1.0  2.0
      4     1.0  2.0  4.0
```
