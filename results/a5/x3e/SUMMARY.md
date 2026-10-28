# X3e: SIW (X3's frozen libraries) against end-to-end learners pretrained in X3's world (X3d) and fine-tuned in the hard world

World: direction-signal noise sigma 10, running forward while the direction is backward costs 8 times more. End-to-end learners trained in this world (600,000 TD3 steps); rules from X3b (SIW averaged over refits). 10 seeds, 100 test episodes.

**Pre-registered:** 2/2 checks hold.

| Check | Pass | Detail |
|---|---|---|
| siw_beats_single_library | ✓ | SIW minus single library +972 [+743, +1201] |
| siw_beats_mlp_belief | ✓ | SIW minus belief network +927 [+720, +1133] |
| exploratory_mlp_belief_minus_map |  | -256 [-590, +79] |
| exploratory_mlp_belief_minus_map_stakes |  | -624 [-856, -392] |
| exploratory_mlp_belief_minus_siw_equal_stakes |  | -359 [-593, -125] |
| exploratory_mlp_belief_minus_oracle |  | -1289 [-1567, -1011] |
| exploratory_single_library_minus_map |  | -301 [-647, +46] |
| exploratory_single_library_minus_map_stakes |  | -669 [-954, -384] |
| exploratory_single_library_minus_siw_equal_stakes |  | -404 [-696, -112] |
| exploratory_single_library_minus_oracle |  | -1334 [-1649, -1019] |

| Agent | Mean return | By seed |
|---|---|---|
| oracle | 2024 | 1879, 2319, 1340, 1855, 1937, 2041, 1981, 2165, 2805, 1918 |
| siw | 1662 | 1359, 1562, 1431, 1565, 1463, 1739, 1630, 2043, 2120, 1708 |
| map_stakes | 1359 | 1126, 1478, 831, 1153, 1361, 1411, 1207, 1646, 2096, 1283 |
| siw_equal_stakes | 1094 | 1072, 1264, 489, 1033, 1088, 1272, 1112, 1216, 1539, 857 |
| avg | 1049 | 1159, 1161, 512, 1007, 972, 1201, 1172, 1254, 1488, 559 |
| map | 991 | 733, 1200, 67, 966, 1044, 1123, 1170, 942, 1756, 906 |
| single_library | 690 | 216, 756, 901, 953, 827, 336, 578, 663, 891, 782 |
| mlp_belief | 735 | 733, 680, 854, 639, 872, 904, 202, 766, 1031, 669 |
| single_library_zero_shot | 977 | 557, 919, 1046, 962, 1130, 906, 1307, 679, 1296, 971 |
| mlp_belief_zero_shot | 895 | 637, 1002, 998, 814, 981, 1125, 930, 518, 917, 1029 |
