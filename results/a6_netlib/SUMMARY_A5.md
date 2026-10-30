# A6(iii): network libraries combined by the rules (A5 seeds 110-119)

**Pre-registered:** 3/3 checks hold.

| Check | Pass | Detail |
|---|---|---|
| hard_network_libraries_siw_beats_learners | ✓ | minus belief network +1125 [+987, +1262], minus single library +991 [+820, +1162] |
| hard_case_libraries_within_15pct | ✓ | SIW over case libraries 1662 vs over networks 1621 (+2.6%) |
| easy_case_libraries_within_15pct | ✓ | SIW over case libraries 3256 vs over networks 3430 (-5.1%) |

Exploratory:

- hard: networks + SIW 1621, whole-action SIW 1380, cost-sensitive MAP 1420, averaging 986, oracle 1796
- hard: SIW over networks minus over cases -41 [-277, +195]
