# A5: fresh-seed confirmation of the HalfCheetah results

New library and learner seeds (110-119, ten seeds), new gate, development and 100-episode test tapes; every setting frozen (configs/a5/x3_protocol.yaml). Each experiment graded by its own pre-registered checks.

Seeds [110, 111, 112, 113, 114, 115, 116, 117, 118, 119]. Learning check (direction known), case library vs network, mean over seeds: regime 0: 5905 vs 6729, regime 1: 6856 vs 6749
**Gate (case libraries within 15% of networks, both directions): PASS**

| Experiment | Development (seeds 0-4) | Confirmation (seeds 110-119) |
|---|---|---|
| X3B: Stakes x identification speed (rules, frozen libraries) | 4/4 met | 4/4 met |
| X3C: SIW vs end-to-end learners, hard world | 2/2 met | 2/2 met |
| X3D: SIW vs end-to-end learners, X3's world | 0/2 met | 0/2 met |
| X3E: SIW vs fine-tuned learners, hard world | 2/2 met | 2/2 met |

Confirmation checks:

| Experiment | Check | Pass | Detail |
|---|---|---|---|
| X3B | slow_siw_beats_map_at_lambda_8 | ✓ | sigma 10, lambda 8: SIW minus MAP +689 [+518, +860] |
| X3B | slow_advantage_over_map_grows_with_lambda | ✓ | sigma 10: 1: +75 -> 2: +109 -> 4: +245 -> 8: +689 |
| X3B | slow_stakes_term_is_the_cause | ✓ | sigma 10, lambda 8: SIW minus SIW with equal stakes +585 [+478, +693] |
| X3B | slow_siw_beats_avg_at_lambda_8 | ✓ | sigma 10, lambda 8: SIW minus averaging +647 [+523, +771] |
| X3C | siw_beats_single_library | ✓ | SIW minus single library +1033 [+800, +1266] |
| X3C | siw_beats_mlp_belief | ✓ | SIW minus belief network +1166 [+971, +1360] |
| X3D | siw_beats_single_library | ✗ | SIW minus single library +404 [-40, +847] |
| X3D | siw_beats_mlp_belief | ✗ | SIW minus belief network +106 [-224, +436] |
| X3E | siw_beats_single_library | ✓ | SIW minus single library +972 [+743, +1201] |
| X3E | siw_beats_mlp_belief | ✓ | SIW minus belief network +927 [+720, +1133] |
