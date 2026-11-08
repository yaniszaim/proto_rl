# R9 exploratory: v2 (online weekday offsets) on Rossmann and the countries (critical ratio 0.7)

Exploratory: these panels motivated the change. Positive = v2 cheaper.

| Dataset | Setting | Comparison | Cost reduction | 95% interval | Series better |
|---|---|---|---|---|---|
| rossmann | unc | v2 vs v1 (R5c, fixed offsets) | +7.2% | [+6.9%, +7.5%] | 1059/1115 |
| rossmann | unc | v2 vs published as specified (mwsqrt_adj) | +20.6% | [+20.2%, +21.0%] | 1115/1115 |
| rossmann | unc | v2 vs best tuned in hindsight (es_0.7_adj) | +3.1% | [+3.0%, +3.3%] | 983/1115 |
| rossmann | cens | v2 vs v1 (R5c, fixed offsets) | +1.6% | [+1.1%, +2.1%] | 621/1115 |
| rossmann | cens | v2 vs published as specified (km_mw_onl) | +7.4% | [+7.0%, +7.8%] | 1018/1115 |
| rossmann | cens | v2 vs best tuned in hindsight (aim_const_onl_0.1) | +3.1% | [+2.7%, +3.5%] | 809/1115 |
