# R4c: inventory on M5, scored 2015-01-01 .. 2016-05-22 (fit 2013-01-01 .. 2014-12-31), 400 series

**Primary (pre-registered):** case-library SIW vs gradient-boosted quantile forecasting, pooled over series and both cost ratios: **+31.3% [+27.9%, +34.6%]**, 364/400 series better -> **met**.

| SIW (case libraries) vs | Series | Critical ratio | Cost reduction | 95% interval | Series better |
|---|---|---|---|---|---|
| gbm | all | both | +31.3% | [+27.9%, +34.6%] | 364/400 |
| gbm | all | 0.5 | +31.1% | [+28.7%, +33.3%] | 316/400 |
| gbm | all | 0.8 | +31.4% | [+26.6%, +35.9%] | 292/400 |
| gbm | mid | both | +34.5% | [+30.2%, +38.5%] | 186/200 |
| gbm | mid | 0.5 | +35.2% | [+32.6%, +37.7%] | 185/200 |
| gbm | mid | 0.8 | +34.2% | [+27.8%, +39.5%] | 125/200 |
| gbm | low | both | +20.6% | [+17.6%, +23.7%] | 178/200 |
| gbm | low | 0.5 | +15.4% | [+12.5%, +18.4%] | 131/200 |
| gbm | low | 0.8 | +22.6% | [+18.7%, +26.8%] | 167/200 |
| gbm_cens | all | both | +1.6% | [+0.0%, +3.3%] | 209/400 |
| gbm_cens | all | 0.5 | +10.3% | [+7.3%, +13.3%] | 221/400 |
| gbm_cens | all | 0.8 | -3.1% | [-5.0%, -1.2%] | 163/400 |
| gbm_cens | mid | both | +3.4% | [+1.5%, +5.4%] | 113/200 |
| gbm_cens | mid | 0.5 | +12.4% | [+8.4%, +16.1%] | 115/200 |
| gbm_cens | mid | 0.8 | -1.5% | [-3.5%, +0.5%] | 84/200 |
| gbm_cens | low | both | -3.7% | [-7.4%, -0.8%] | 96/200 |
| gbm_cens | low | 0.5 | +3.7% | [+1.2%, +6.0%] | 106/200 |
| gbm_cens | low | 0.8 | -7.3% | [-12.2%, -3.5%] | 79/200 |
| adaptive_quantile | all | both | +39.2% | [+36.1%, +42.2%] | 372/400 |
| adaptive_quantile | all | 0.5 | +25.4% | [+22.9%, +28.0%] | 317/400 |
| adaptive_quantile | all | 0.8 | +44.0% | [+40.7%, +47.2%] | 373/400 |
| adaptive_quantile | mid | both | +42.8% | [+39.4%, +46.2%] | 190/200 |
| adaptive_quantile | mid | 0.5 | +29.2% | [+26.2%, +32.1%] | 182/200 |
| adaptive_quantile | mid | 0.8 | +47.6% | [+44.0%, +51.1%] | 189/200 |
| adaptive_quantile | low | both | +26.5% | [+23.3%, +29.5%] | 182/200 |
| adaptive_quantile | low | 0.5 | +11.9% | [+9.2%, +14.6%] | 135/200 |
| adaptive_quantile | low | 0.8 | +31.4% | [+27.9%, +34.8%] | 184/200 |
| gbm_belief | all | both | +1.4% | [-0.1%, +2.8%] | 238/400 |
| gbm_belief | all | 0.5 | +8.8% | [+6.4%, +11.1%] | 267/400 |
| gbm_belief | all | 0.8 | -2.5% | [-4.3%, -0.9%] | 184/400 |
| gbm_belief | mid | both | +0.8% | [-1.3%, +2.6%] | 117/200 |
| gbm_belief | mid | 0.5 | +9.7% | [+6.5%, +12.6%] | 141/200 |
| gbm_belief | mid | 0.8 | -4.1% | [-6.3%, -2.1%] | 81/200 |
| gbm_belief | low | both | +3.0% | [+1.4%, +4.7%] | 121/200 |
| gbm_belief | low | 0.5 | +6.3% | [+4.1%, +8.6%] | 126/200 |
| gbm_belief | low | 0.8 | +1.5% | [-0.2%, +3.2%] | 103/200 |
| map_cases | all | both | +12.2% | [+10.3%, +14.1%] | 307/400 |
| map_cases | all | 0.5 | +7.4% | [+6.3%, +8.4%] | 273/400 |
| map_cases | all | 0.8 | +14.3% | [+11.8%, +16.8%] | 298/400 |
| map_cases | mid | both | +13.1% | [+10.8%, +15.4%] | 167/200 |
| map_cases | mid | 0.5 | +8.6% | [+7.4%, +9.9%] | 174/200 |
| map_cases | mid | 0.8 | +15.1% | [+12.0%, +18.1%] | 159/200 |
| map_cases | low | both | +9.7% | [+6.4%, +13.5%] | 140/200 |
| map_cases | low | 0.5 | +3.5% | [+2.1%, +4.9%] | 99/200 |
| map_cases | low | 0.8 | +12.1% | [+7.8%, +16.9%] | 139/200 |
| avg_cases | all | both | +0.3% | [-0.4%, +1.0%] | 201/400 |
| avg_cases | all | 0.5 | +1.6% | [+0.6%, +2.5%] | 232/400 |
| avg_cases | all | 0.8 | -0.3% | [-1.4%, +0.8%] | 166/400 |
| avg_cases | mid | both | +0.1% | [-0.8%, +0.9%] | 93/200 |
| avg_cases | mid | 0.5 | +1.6% | [+0.5%, +2.8%] | 126/200 |
| avg_cases | mid | 0.8 | -0.7% | [-2.2%, +0.8%] | 76/200 |
| avg_cases | low | both | +0.9% | [+0.2%, +1.8%] | 108/200 |
| avg_cases | low | 0.5 | +1.4% | [-0.2%, +2.9%] | 106/200 |
| avg_cases | low | 0.8 | +0.7% | [-0.6%, +2.4%] | 90/200 |
| siw_poisson | all | both | -0.6% | [-0.9%, -0.3%] | 142/400 |
| siw_poisson | all | 0.5 | +0.0% | [-0.3%, +0.4%] | 158/400 |
| siw_poisson | all | 0.8 | -0.9% | [-1.3%, -0.5%] | 134/400 |
| siw_poisson | mid | both | -0.4% | [-0.7%, -0.0%] | 72/200 |
| siw_poisson | mid | 0.5 | +0.3% | [-0.1%, +0.7%] | 96/200 |
| siw_poisson | mid | 0.8 | -0.7% | [-1.2%, -0.2%] | 62/200 |
| siw_poisson | low | both | -1.0% | [-1.7%, -0.5%] | 70/200 |
| siw_poisson | low | 0.5 | -0.7% | [-1.3%, -0.1%] | 62/200 |
| siw_poisson | low | 0.8 | -1.2% | [-2.0%, -0.5%] | 72/200 |
| es_cens | all | both | +31.9% | [+28.7%, +35.2%] | 338/400 |
| es_cens | all | 0.5 | +30.5% | [+27.5%, +33.4%] | 312/400 |
| es_cens | all | 0.8 | +32.5% | [+28.4%, +36.7%] | 317/400 |
| es_cens | mid | both | +36.5% | [+32.8%, +39.8%] | 182/200 |
| es_cens | mid | 0.5 | +35.3% | [+32.0%, +38.3%] | 182/200 |
| es_cens | mid | 0.8 | +37.0% | [+31.9%, +41.4%] | 164/200 |
| es_cens | low | both | +15.4% | [+12.2%, +18.5%] | 156/200 |
| es_cens | low | 0.5 | +11.4% | [+8.3%, +14.6%] | 130/200 |
| es_cens | low | 0.8 | +17.0% | [+13.1%, +21.0%] | 153/200 |

| Policy | Test cost, ratio 0.5 | Test cost, ratio 0.8 | Zero-stock days (0.5 / 0.8) |
|---|---|---|---|
| siw_cases | 412,321 | 884,373 | 27.9% / 5.8% |
| siw_poisson | 412,478 | 876,902 | 27.3% / 5.6% |
| avg_cases | 418,899 | 881,588 | 17.9% / 5.1% |
| map_cases | 445,156 | 1,031,817 | 32.2% / 15.7% |
| adaptive_quantile | 552,970 | 1,579,175 | 68.8% / 39.3% |
| gbm | 598,167 | 1,288,373 | 85.7% / 42.5% |
| gbm_belief | 452,200 | 862,462 | 45.6% / 7.9% |
| gbm_cens | 459,724 | 858,049 | 55.0% / 1.4% |
| es_cens | 593,260 | 1,310,983 | 68.6% / 31.8% |

Case libraries: median 30 real days per (regime, weekday) library; 8.4% of libraries fall back to the Poisson model (< 5 days).
