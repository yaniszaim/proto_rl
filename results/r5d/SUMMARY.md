# R5d: censored newsvendor with equal information (critical ratio 0.7)

Cost reduction of R5c-censored relative to each baseline (positive = ours cheaper); every method sees the 60-day burn-in uncensored; 95% interval: bootstrap over series.

| Dataset | Baseline | Variant | Cost reduction | 95% interval | Series better |
|---|---|---|---|---|---|
| owid_countries | KM-SAA (Huh et al. 2011) | km_saa_onl | +47.4% | [+40.1%, +54.0%] | 53/55 |
| owid_countries | KM moving window (Keskin et al. + KM) | km_mw_onl | +1.3% | [-9.7%, +8.7%] | 30/55 |
| owid_countries | KM window, length tuned in hindsight | km_w7_onl | -25.3% | [-41.8%, -13.8%] | 7/55 |
| owid_countries | Chen et al. (2025) Alg. 2 | chen | +75.2% | [+68.7%, +80.1%] | 55/55 |
| owid_countries | ES, stockout-corrected | es_cens | +36.0% | [+23.6%, +49.2%] | 52/55 |
| owid_countries | AIM (Huh & Rusmevichientong 2009), step tuned in hindsight | aim_const_onl_3.0 | +7.8% | [-6.4%, +17.8%] | 36/55 |
| owid_countries | best published, chosen in hindsight | km_w7_onl | -25.3% | [-41.8%, -13.8%] | 7/55 |
| owid_countries | (check) R5c total, this run vs R5c's run |  | -0.1% |  | 0/55 |
| rossmann | KM-SAA (Huh et al. 2011) | km_saa_onl | +10.3% | [+9.5%, +11.3%] | 1007/1115 |
| rossmann | KM moving window (Keskin et al. + KM) | km_mw_onl | +6.0% | [+5.3%, +6.5%] | 924/1115 |
| rossmann | KM window, length tuned in hindsight | km_w14_onl | +5.4% | [+4.8%, +6.0%] | 928/1115 |
| rossmann | Chen et al. (2025) Alg. 2 | chen_adj | +74.7% | [+74.4%, +75.1%] | 1115/1115 |
| rossmann | ES, stockout-corrected | es_cens | +41.5% | [+39.9%, +42.9%] | 1101/1115 |
| rossmann | AIM (Huh & Rusmevichientong 2009), step tuned in hindsight | aim_const_onl_0.1 | +1.6% | [+0.9%, +2.2%] | 725/1115 |
| rossmann | best published, chosen in hindsight | aim_const_onl_0.1 | +1.6% | [+0.9%, +2.2%] | 725/1115 |
| rossmann | (check) R5c total, this run vs R5c's run |  | +0.1% |  | 0/1115 |
| m5 | KM-SAA (Huh et al. 2011) | km_saa | +0.4% | [-5.6%, +4.9%] | 377/600 |
| m5 | KM moving window (Keskin et al. + KM) | km_mw | +18.6% | [+14.3%, +23.0%] | 389/600 |
| m5 | KM window, length tuned in hindsight | km_w112 | +7.8% | [+0.6%, +14.0%] | 354/600 |
| m5 | Chen et al. (2025) Alg. 2 | chen | +54.7% | [+48.5%, +59.4%] | 599/600 |
| m5 | ES, stockout-corrected | es_cens | +36.5% | [+31.0%, +40.4%] | 582/600 |
| m5 | AIM (Huh & Rusmevichientong 2009), step tuned in hindsight | aim_const_0.3 | -9.0% | [-13.5%, -5.5%] | 165/600 |
| m5 | best published, chosen in hindsight | aim_const_0.3 | -9.0% | [-13.5%, -5.5%] | 165/600 |
| m5 | (check) R5c total, this run vs R5c's run |  | +0.5% |  | 0/600 |
