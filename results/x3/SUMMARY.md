# X3: HalfCheetah with a hidden, switching direction

Mean undiscounted return per 1000-step episode over seeds (higher is better), and the gap to the oracle.

| Agent | Return | Gap to oracle |
|---|---|---|
| oracle | 3415 | +0.0% |
| siw | 3379 | +1.1% |
| map | 2632 | +22.9% |
| avg | 2915 | +14.6% |
| mlp_belief | 2961 | +13.3% |
| single_library | 3036 | +11.1% |
| history | 444 | +87.0% |
| none | 0 | +100.0% |

Velocity model R^2 (held out): [0.999, 0.999, 0.999, 0.999, 0.999]; kappa chosen on development episodes: [1.0, 2.0, 1.0, 4.0, 2.0].
Learning check (direction known): case library vs network return: regime 0: 6336 vs 7294, regime 1: 6629 vs 6464

| Check | Pass | Detail |
|---|---|---|
| gate_case_libraries_learn | ✓ | direction-known case library within the tolerance of a direction-known network, both directions |
| siw_beats_single_library | ✗ | return difference +343 [-545, +1231] |
| siw_beats_avg | ✗ | return difference +464 [-130, +1058] |
| siw_gap_to_oracle | ✓ | +1.1% (allowed up to 20%) |
| avg_below_half_of_siw | ✗ | averaging 2915 vs SIW 3379 (no control 0) |
| exploratory_siw_vs_mlp_belief |  | +418 [-402, +1237] |
| exploratory_siw_vs_history |  | +2935 [+2105, +3765] |
| exploratory_siw_vs_map |  | +747 [+50, +1443] |
