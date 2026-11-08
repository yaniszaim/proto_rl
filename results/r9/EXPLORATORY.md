# R9 exploratory: v2 (online weekday offsets) on Rossmann and the countries (critical ratio 0.7)

Exploratory: these panels motivated the change. Positive = v2 cheaper.

| Dataset | Setting | Comparison | Cost reduction | 95% interval | Series better |
|---|---|---|---|---|---|
| rossmann | unc | v2 vs v1 (R5c, fixed offsets) | +7.2% | [+6.9%, +7.5%] | 1059/1115 |
| rossmann | unc | v2 vs published as specified (mwsqrt_adj) | +20.6% | [+20.2%, +21.0%] | 1115/1115 |
| rossmann | unc | v2 vs best tuned in hindsight (es_0.7_adj) | +3.1% | [+3.0%, +3.3%] | 983/1115 |
| rossmann | unc | v2 (v2_K4_a0.3_unc) vs best (es_0.7_adj), both tuned on 30% | +3.2% | [+3.0%, +3.5%] | 693/781 |
| rossmann | cens | v2 vs v1 (R5c, fixed offsets) | +1.6% | [+1.1%, +2.1%] | 621/1115 |
| rossmann | cens | v2 vs published as specified (km_mw_onl) | +7.4% | [+7.0%, +7.8%] | 1018/1115 |
| rossmann | cens | v2 vs best tuned in hindsight (aim_const_onl_0.1) | +3.1% | [+2.7%, +3.5%] | 809/1115 |
| rossmann | cens | v2 (v2_K4_a0.1_cens) vs best (aim_const_onl_0.1), both tuned on 30% | +7.4% | [+6.9%, +7.9%] | 694/781 |
| owid_countries | unc | v2 vs v1 (R5c, fixed offsets) | +17.4% | [+11.9%, +23.4%] | 54/55 |
| owid_countries | unc | v2 vs published as specified (mwsqrt_adj) | +30.1% | [+16.7%, +40.2%] | 54/55 |
| owid_countries | unc | v2 vs best tuned in hindsight (mw7_adj) | -11.7% | [-25.1%, -1.3%] | 30/55 |
| owid_countries | unc | v2 (v2_K4_a0.3_unc) vs best (mw7_adj), both tuned on 30% | -13.7% | [-29.0%, -0.2%] | 24/39 |
| owid_countries | cens | v2 vs v1 (R5c, fixed offsets) | +10.8% | [+2.9%, +19.4%] | 53/55 |
| owid_countries | cens | v2 vs published as specified (km_mw_onl) | +11.9% | [+6.0%, +19.0%] | 42/55 |
| owid_countries | cens | v2 vs best tuned in hindsight (km_w7_onl) | -11.8% | [-16.1%, -6.7%] | 16/55 |
| owid_countries | cens | v2 (v2_K4_a0.3_cens) vs best (km_w7_onl), both tuned on 30% | -12.8% | [-17.0%, -8.3%] | 11/39 |
