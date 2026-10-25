# X3e: SIW (X3's frozen libraries) against end-to-end learners pretrained in X3's world (X3d) and fine-tuned in the hard world

World: direction-signal noise sigma 10, running forward while the direction is backward costs 8 times more. End-to-end learners trained in this world (600,000 TD3 steps); rules from X3b (SIW averaged over refits). 5 seeds, 100 test episodes.

**Pre-registered:** 2/2 checks hold.

| Check | Pass | Detail |
|---|---|---|
| siw_beats_single_library | ✓ | SIW minus single library +915 [+494, +1335] |
| siw_beats_mlp_belief | ✓ | SIW minus belief network +819 [+289, +1349] |
| exploratory_mlp_belief_minus_map |  | +159 [-634, +952] |
| exploratory_mlp_belief_minus_map_stakes |  | -378 [-1038, +283] |
| exploratory_mlp_belief_minus_siw_equal_stakes |  | -48 [-757, +662] |
| exploratory_mlp_belief_minus_oracle |  | -1086 [-1809, -362] |
| exploratory_single_library_minus_map |  | +63 [-650, +776] |
| exploratory_single_library_minus_map_stakes |  | -473 [-1077, +130] |
| exploratory_single_library_minus_siw_equal_stakes |  | -143 [-790, +504] |
| exploratory_single_library_minus_oracle |  | -1181 [-1803, -560] |

| Agent | Mean return | By seed |
|---|---|---|
| oracle | 1910 | 2405, 1629, 1326, 1771, 2422 |
| siw | 1644 | 1910, 1584, 1156, 1564, 2005 |
| map_stakes | 1202 | 1777, 1119, 666, 854, 1597 |
| siw_equal_stakes | 872 | 1357, 970, 155, 528, 1354 |
| avg | 872 | 1395, 966, 105, 606, 1289 |
| map | 666 | 1243, 241, 233, 291, 1322 |
| single_library | 729 | 625, 808, 720, 675, 819 |
| mlp_belief | 825 | 762, 1030, 942, 613, 776 |
| single_library_zero_shot | 930 | 641, 1085, 958, 1050, 917 |
| mlp_belief_zero_shot | 915 | 841, 1062, 1054, 804, 811 |
