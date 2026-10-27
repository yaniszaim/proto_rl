# TC3: three regimes (ideal libraries, exact three-regime Bayes agent)

**Pre-registered:** 2/4 checks hold.

| Check | Pass | Detail |
|---|---|---|
| siw_within_5pct_of_bayes | ✗ | M3-E +1.3%, M3-U +1.7%, G3-E +5.9%, G3-U +13.8% |
| averaging_trapped_mirror_plus_inert | ✓ | M3-E +92%, M3-U +169% (needs >= +50%) |
| map_loses_with_unequal_stakes | ✗ | M3-U: MAP +141.1% vs SIW +1.7%, G3-U: MAP +5.1% vs SIW +13.8% (needs a 5-point gap) |
| simplex_grid_accurate | ✓ | M3-U Bayes cost 28.8803 (20 divisions) vs 28.8865 (30 divisions): -0.02% (needs within 1%) |

REC against the Bayes agent (rows: worlds; columns: rules)

```
rule     avg    map   none   siw  stakes
world                                   
M3-E    91.6   66.0   91.6   1.3    91.6
M3-U   169.2  141.1  190.6   1.7    65.2
G3-E   114.6    2.6  280.8   5.9    89.8
G3-U   129.1    5.1  305.8  13.8   110.1
```
