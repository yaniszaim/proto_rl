# X3d: SIW (X3's frozen libraries) against end-to-end learners in X3's world, on X3b's 100-episode tape

World: direction-signal noise sigma 1, equal stakes. End-to-end learners trained in this world (600,000 TD3 steps); rules from X3b (SIW averaged over refits). 5 seeds, 100 test episodes.

**Pre-registered:** 0/2 checks hold.

| Check | Pass | Detail |
|---|---|---|
| siw_beats_single_library | ✗ | SIW minus single library +206 [-804, +1216] |
| siw_beats_mlp_belief | ✗ | SIW minus belief network +276 [-597, +1149] |
| exploratory_mlp_belief_minus_map |  | +273 [-1072, +1619] |
| exploratory_mlp_belief_minus_map_stakes |  | +273 [-1072, +1619] |
| exploratory_mlp_belief_minus_siw_equal_stakes |  | -276 [-1149, +597] |
| exploratory_mlp_belief_minus_oracle |  | -360 [-1121, +402] |
| exploratory_single_library_minus_map |  | +343 [-1153, +1839] |
| exploratory_single_library_minus_map_stakes |  | +343 [-1153, +1839] |
| exploratory_single_library_minus_siw_equal_stakes |  | -206 [-1216, +804] |
| exploratory_single_library_minus_oracle |  | -289 [-1180, +601] |

| Agent | Mean return | By seed |
|---|---|---|
| oracle | 3425 | 4024, 3102, 2600, 3287, 4111 |
| siw | 3341 | 4048, 2944, 2566, 3001, 4147 |
| map_stakes | 2792 | 3914, 2333, 1706, 1996, 4010 |
| siw_equal_stakes | 3341 | 4048, 2944, 2566, 3001, 4147 |
| avg | 3122 | 3928, 2691, 2065, 2880, 4046 |
| map | 2792 | 3914, 2333, 1706, 1996, 4010 |
| single_library | 3135 | 2882, 3226, 3012, 3428, 3128 |
| mlp_belief | 3065 | 3153, 3196, 2847, 3162, 2968 |
