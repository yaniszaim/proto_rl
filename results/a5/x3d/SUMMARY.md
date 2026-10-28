# X3d: SIW (X3's frozen libraries) against end-to-end learners in X3's world, on X3b's 100-episode tape

World: direction-signal noise sigma 1, equal stakes. End-to-end learners trained in this world (600,000 TD3 steps); rules from X3b (SIW averaged over refits). 10 seeds, 100 test episodes.

**Pre-registered:** 0/2 checks hold.

| Check | Pass | Detail |
|---|---|---|
| siw_beats_single_library | ✗ | SIW minus single library +404 [-40, +847] |
| siw_beats_mlp_belief | ✗ | SIW minus belief network +106 [-224, +436] |
| exploratory_mlp_belief_minus_map |  | +103 [-323, +528] |
| exploratory_mlp_belief_minus_map_stakes |  | +103 [-323, +528] |
| exploratory_mlp_belief_minus_siw_equal_stakes |  | -106 [-436, +224] |
| exploratory_mlp_belief_minus_oracle |  | -169 [-525, +186] |
| exploratory_single_library_minus_map |  | -195 [-682, +292] |
| exploratory_single_library_minus_map_stakes |  | -195 [-682, +292] |
| exploratory_single_library_minus_siw_equal_stakes |  | -404 [-847, +40] |
| exploratory_single_library_minus_oracle |  | -467 [-957, +22] |

| Agent | Mean return | By seed |
|---|---|---|
| oracle | 3319 | 3000, 3645, 3164, 2753, 3220, 3335, 2912, 3353, 4365, 3445 |
| siw | 3256 | 2836, 3477, 3021, 2888, 3203, 3296, 2986, 3117, 4339, 3393 |
| map_stakes | 3047 | 2489, 3549, 2840, 2407, 2812, 3262, 2764, 2824, 4361, 3165 |
| siw_equal_stakes | 3256 | 2836, 3477, 3021, 2888, 3203, 3296, 2986, 3117, 4339, 3393 |
| avg | 3201 | 2897, 3615, 3012, 2827, 2905, 2957, 2966, 3025, 4416, 3388 |
| map | 3047 | 2489, 3549, 2840, 2407, 2812, 3262, 2764, 2824, 4361, 3165 |
| single_library | 2852 | 1237, 2746, 3173, 2740, 3331, 3006, 3467, 2539, 3271, 3009 |
| mlp_belief | 3150 | 2774, 3293, 3103, 3329, 3331, 3256, 3051, 2982, 3018, 3360 |
