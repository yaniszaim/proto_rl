# X3c: SIW (X3's frozen libraries) against end-to-end learners in the hard HalfCheetah world

World: direction-signal noise sigma 10, running forward while the direction is backward costs 8 times more. End-to-end learners trained in this world (600,000 TD3 steps); rules from X3b (SIW averaged over refits). 5 seeds, 100 test episodes.

**Pre-registered:** 2/2 checks hold.

| Check | Pass | Detail |
|---|---|---|
| siw_beats_single_library | ✓ | SIW minus single library +1226 [+975, +1476] |
| siw_beats_mlp_belief | ✓ | SIW minus belief network +1144 [+769, +1519] |
| exploratory_mlp_belief_minus_map |  | -166 [-826, +493] |
| exploratory_mlp_belief_minus_map_stakes |  | -703 [-1258, -147] |
| exploratory_mlp_belief_minus_siw_equal_stakes |  | -373 [-1006, +260] |
| exploratory_mlp_belief_minus_oracle |  | -1411 [-1949, -873] |
| exploratory_single_library_minus_map |  | -248 [-729, +233] |
| exploratory_single_library_minus_map_stakes |  | -784 [-1184, -384] |
| exploratory_single_library_minus_siw_equal_stakes |  | -454 [-954, +45] |
| exploratory_single_library_minus_oracle |  | -1492 [-1841, -1144] |

| Agent | Mean return | By seed |
|---|---|---|
| oracle | 1910 | 2405, 1629, 1326, 1771, 2422 |
| siw | 1644 | 1910, 1584, 1156, 1564, 2005 |
| map_stakes | 1202 | 1777, 1119, 666, 854, 1597 |
| siw_equal_stakes | 872 | 1357, 970, 155, 528, 1354 |
| avg | 872 | 1395, 966, 105, 606, 1289 |
| map | 666 | 1243, 241, 233, 291, 1322 |
| single_library | 418 | 739, 161, 136, 503, 552 |
| mlp_belief | 500 | 627, 372, 388, 640, 471 |
