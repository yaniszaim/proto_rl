# X3c: SIW (X3's frozen libraries) against end-to-end learners in the hard HalfCheetah world

World: direction-signal noise sigma 10, running forward while the direction is backward costs 8 times more. End-to-end learners trained in this world (600,000 TD3 steps); rules from X3b (SIW averaged over refits). 10 seeds, 100 test episodes.

**Pre-registered:** 2/2 checks hold.

| Check | Pass | Detail |
|---|---|---|
| siw_beats_single_library | ✓ | SIW minus single library +1033 [+800, +1266] |
| siw_beats_mlp_belief | ✓ | SIW minus belief network +1166 [+971, +1360] |
| exploratory_mlp_belief_minus_map |  | -495 [-827, -163] |
| exploratory_mlp_belief_minus_map_stakes |  | -863 [-1110, -617] |
| exploratory_mlp_belief_minus_siw_equal_stakes |  | -598 [-825, -371] |
| exploratory_mlp_belief_minus_oracle |  | -1528 [-1805, -1251] |
| exploratory_single_library_minus_map |  | -362 [-706, -17] |
| exploratory_single_library_minus_map_stakes |  | -730 [-1028, -432] |
| exploratory_single_library_minus_siw_equal_stakes |  | -465 [-721, -209] |
| exploratory_single_library_minus_oracle |  | -1395 [-1704, -1086] |

| Agent | Mean return | By seed |
|---|---|---|
| oracle | 2024 | 1879, 2319, 1340, 1855, 1937, 2041, 1981, 2165, 2805, 1918 |
| siw | 1662 | 1359, 1562, 1431, 1565, 1463, 1739, 1630, 2043, 2120, 1708 |
| map_stakes | 1359 | 1126, 1478, 831, 1153, 1361, 1411, 1207, 1646, 2096, 1283 |
| siw_equal_stakes | 1094 | 1072, 1264, 489, 1033, 1088, 1272, 1112, 1216, 1539, 857 |
| avg | 1049 | 1159, 1161, 512, 1007, 972, 1201, 1172, 1254, 1488, 559 |
| map | 991 | 733, 1200, 67, 966, 1044, 1123, 1170, 942, 1756, 906 |
| single_library | 629 | 644, 778, 654, 771, 526, 294, 767, 679, 494, 684 |
| mlp_belief | 496 | 505, 575, 572, -16, 501, 539, 588, 708, 537, 450 |
