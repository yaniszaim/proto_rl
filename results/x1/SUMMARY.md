# X1: Pendulum with a hidden, switching actuator

Mean discounted cost over seeds (lower is better) and the gap to the regime-known oracle.

| Agent | P-E cost | P-E gap | P-U cost | P-U gap |
|---|---|---|---|---|
| oracle | 126.6 | +0.0% | 184.9 | +0.0% |
| siw | 156.4 | +23.5% | 236.3 | +27.8% |
| map | 156.4 | +23.5% | 234.8 | +26.9% |
| avg | 296.1 | +133.8% | 373.6 | +102.0% |
| mlp_belief | 154.0 | +21.6% | 235.1 | +27.1% |
| single_library | 153.9 | +21.5% | 234.1 | +26.6% |
| history | 308.3 | +143.5% | 370.9 | +100.6% |
| none | 548.3 | +333.0% | 548.3 | +196.5% |

Learning check (regime known): case library vs network, mean over seeds: gain -1: +0.1%, gain -0.5: -0.2%, gain +1: +0.0%

Pre-registered checks: see predictions_check.csv

| Check | Pass | Detail |
|---|---|---|
| gate_case_libraries_learn | ✓ | regime-known case library within the tolerance of a regime-known network for every gain |
| P-E_avg_trapped | ✗ | averaging 296.1 vs no control 548.3 |
| P-E_siw_beats_single_library | ✗ | SIW minus single_library: +1.6% [+0.1%, +3.2%] of single_library's cost |
| P-E_siw_beats_avg | ✓ | SIW minus avg: -47.1% [-49.4%, -44.8%] of avg's cost |
| P-E_siw_gap_to_oracle | ✗ | +23.5% [+21.6%, +25.5%] (allowed up to +15%) |
| exploratory_P-E_siw_vs_mlp_belief |  | +1.6% [+0.2%, +3.0%] |
| exploratory_P-E_siw_vs_history |  | -48.7% [-55.8%, -41.6%] |
| exploratory_P-E_siw_vs_map |  | +0.1% [-0.7%, +0.8%] |
| P-U_avg_trapped | ✗ | averaging 373.6 vs no control 548.3 |
| P-U_siw_beats_single_library | ✗ | SIW minus single_library: +0.9% [-0.1%, +2.0%] of single_library's cost |
| P-U_siw_beats_avg | ✓ | SIW minus avg: -36.7% [-39.1%, -34.3%] of avg's cost |
| P-U_siw_gap_to_oracle | ✗ | +27.8% [+26.5%, +29.0%] (allowed up to +15%) |
| exploratory_P-U_siw_vs_mlp_belief |  | +0.5% [-1.0%, +2.0%] |
| exploratory_P-U_siw_vs_history |  | -36.3% [-37.8%, -34.8%] |
| exploratory_P-U_siw_vs_map |  | +0.6% [+0.1%, +1.2%] |
| P-U_siw_beats_map | ✗ | SIW minus MAP +0.6% [+0.1%, +1.2%] (unequal stakes) |
