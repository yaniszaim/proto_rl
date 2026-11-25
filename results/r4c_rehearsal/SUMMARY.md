# R4c: inventory on M5, scored 2014-01-01 .. 2014-12-31 (fit 2012-01-01 .. 2013-12-31), 400 series

**Primary (pre-registered):** case-library SIW vs gradient-boosted quantile forecasting, pooled over series and both cost ratios: **+11.1% [+8.5%, +13.6%]**, 268/400 series better -> **met**.

| SIW (case libraries) vs | Series | Critical ratio | Cost reduction | 95% interval | Series better |
|---|---|---|---|---|---|
| gbm | all | both | +11.1% | [+8.5%, +13.6%] | 268/400 |
| gbm | all | 0.5 | +29.7% | [+26.5%, +32.8%] | 301/400 |
| gbm | all | 0.8 | -1.6% | [-4.2%, +0.8%] | 176/400 |
| gbm | mid | both | +12.9% | [+9.7%, +15.8%] | 150/200 |
| gbm | mid | 0.5 | +34.1% | [+30.5%, +37.4%] | 177/200 |
| gbm | mid | 0.8 | -3.1% | [-6.4%, +0.0%] | 83/200 |
| gbm | low | both | +5.1% | [+2.4%, +7.8%] | 118/200 |
| gbm | low | 0.5 | +10.0% | [+6.9%, +13.3%] | 124/200 |
| gbm | low | 0.8 | +2.7% | [-0.6%, +6.1%] | 93/200 |
| gbm_cens | all | both | -2.7% | [-4.8%, -0.7%] | 162/400 |
| gbm_cens | all | 0.5 | +2.9% | [-0.5%, +6.1%] | 203/400 |
| gbm_cens | all | 0.8 | -5.6% | [-7.3%, -3.9%] | 130/400 |
| gbm_cens | mid | both | -2.3% | [-5.1%, +0.1%] | 90/200 |
| gbm_cens | mid | 0.5 | +3.5% | [-0.8%, +7.4%] | 105/200 |
| gbm_cens | mid | 0.8 | -5.4% | [-7.6%, -3.3%] | 71/200 |
| gbm_cens | low | both | -3.9% | [-6.1%, -1.9%] | 72/200 |
| gbm_cens | low | 0.5 | +0.7% | [-2.2%, +3.8%] | 98/200 |
| gbm_cens | low | 0.8 | -6.2% | [-8.5%, -4.2%] | 59/200 |
| adaptive_quantile | all | both | +27.5% | [+24.5%, +30.4%] | 348/400 |
| adaptive_quantile | all | 0.5 | +17.2% | [+14.4%, +20.0%] | 290/400 |
| adaptive_quantile | all | 0.8 | +31.5% | [+28.3%, +34.6%] | 354/400 |
| adaptive_quantile | mid | both | +29.3% | [+25.6%, +32.6%] | 171/200 |
| adaptive_quantile | mid | 0.5 | +20.0% | [+16.6%, +23.1%] | 168/200 |
| adaptive_quantile | mid | 0.8 | +33.0% | [+29.1%, +36.5%] | 172/200 |
| adaptive_quantile | low | both | +21.2% | [+18.5%, +23.8%] | 177/200 |
| adaptive_quantile | low | 0.5 | +6.8% | [+3.9%, +9.6%] | 122/200 |
| adaptive_quantile | low | 0.8 | +26.2% | [+23.2%, +29.0%] | 182/200 |
| gbm_belief | all | both | -3.9% | [-6.2%, -1.7%] | 174/400 |
| gbm_belief | all | 0.5 | -1.1% | [-4.2%, +1.7%] | 193/400 |
| gbm_belief | all | 0.8 | -5.2% | [-7.3%, -3.2%] | 146/400 |
| gbm_belief | mid | both | -4.4% | [-7.6%, -1.6%] | 96/200 |
| gbm_belief | mid | 0.5 | -1.2% | [-5.1%, +2.5%] | 105/200 |
| gbm_belief | mid | 0.8 | -6.0% | [-8.9%, -3.3%] | 75/200 |
| gbm_belief | low | both | -2.2% | [-4.3%, -0.3%] | 78/200 |
| gbm_belief | low | 0.5 | -0.8% | [-3.4%, +1.8%] | 88/200 |
| gbm_belief | low | 0.8 | -2.9% | [-5.0%, -0.9%] | 71/200 |
| map_cases | all | both | +4.7% | [+3.4%, +5.9%] | 271/400 |
| map_cases | all | 0.5 | +6.1% | [+5.1%, +7.1%] | 272/400 |
| map_cases | all | 0.8 | +4.0% | [+2.2%, +5.6%] | 246/400 |
| map_cases | mid | both | +4.7% | [+3.1%, +6.2%] | 141/200 |
| map_cases | mid | 0.5 | +6.3% | [+5.1%, +7.5%] | 154/200 |
| map_cases | mid | 0.8 | +3.9% | [+1.7%, +6.0%] | 126/200 |
| map_cases | low | both | +4.6% | [+2.8%, +6.3%] | 130/200 |
| map_cases | low | 0.5 | +5.6% | [+4.0%, +7.4%] | 118/200 |
| map_cases | low | 0.8 | +4.1% | [+1.8%, +6.2%] | 120/200 |
| avg_cases | all | both | -0.5% | [-1.2%, +0.0%] | 189/400 |
| avg_cases | all | 0.5 | +4.2% | [+3.4%, +5.1%] | 254/400 |
| avg_cases | all | 0.8 | -2.9% | [-4.1%, -1.9%] | 135/400 |
| avg_cases | mid | both | -0.7% | [-1.6%, -0.0%] | 91/200 |
| avg_cases | mid | 0.5 | +3.8% | [+2.9%, +4.9%] | 129/200 |
| avg_cases | mid | 0.8 | -3.1% | [-4.5%, -1.8%] | 68/200 |
| avg_cases | low | both | +0.1% | [-0.7%, +0.8%] | 98/200 |
| avg_cases | low | 0.5 | +5.3% | [+3.8%, +7.1%] | 125/200 |
| avg_cases | low | 0.8 | -2.4% | [-4.0%, -1.2%] | 67/200 |
| siw_poisson | all | both | -0.9% | [-1.2%, -0.6%] | 129/400 |
| siw_poisson | all | 0.5 | -0.4% | [-0.8%, -0.0%] | 154/400 |
| siw_poisson | all | 0.8 | -1.1% | [-1.5%, -0.7%] | 130/400 |
| siw_poisson | mid | both | -0.7% | [-1.0%, -0.3%] | 69/200 |
| siw_poisson | mid | 0.5 | -0.3% | [-0.6%, +0.1%] | 83/200 |
| siw_poisson | mid | 0.8 | -0.8% | [-1.3%, -0.4%] | 76/200 |
| siw_poisson | low | both | -1.6% | [-2.2%, -0.9%] | 60/200 |
| siw_poisson | low | 0.5 | -0.8% | [-1.8%, -0.0%] | 71/200 |
| siw_poisson | low | 0.8 | -1.9% | [-2.7%, -1.1%] | 54/200 |
| es_cens | all | both | +22.2% | [+18.4%, +26.2%] | 301/400 |
| es_cens | all | 0.5 | +23.7% | [+19.9%, +27.3%] | 284/400 |
| es_cens | all | 0.8 | +21.5% | [+16.7%, +26.6%] | 275/400 |
| es_cens | mid | both | +25.4% | [+20.7%, +29.8%] | 165/200 |
| es_cens | mid | 0.5 | +27.8% | [+23.5%, +31.7%] | 169/200 |
| es_cens | mid | 0.8 | +24.2% | [+17.8%, +29.9%] | 140/200 |
| es_cens | low | both | +10.1% | [+6.9%, +13.3%] | 136/200 |
| es_cens | low | 0.5 | +6.0% | [+2.9%, +8.8%] | 115/200 |
| es_cens | low | 0.8 | +11.8% | [+7.9%, +15.8%] | 135/200 |

| Policy | Test cost, ratio 0.5 | Test cost, ratio 0.8 | Zero-stock days (0.5 / 0.8) |
|---|---|---|---|
| siw_cases | 309,382 | 657,218 | 15.9% / 0.3% |
| siw_poisson | 308,152 | 650,074 | 15.7% / 0.1% |
| avg_cases | 322,916 | 638,459 | 11.0% / 0.3% |
| map_cases | 329,600 | 684,489 | 21.1% / 5.1% |
| adaptive_quantile | 373,857 | 958,816 | 60.2% / 29.0% |
| gbm | 440,041 | 647,074 | 83.1% / 8.8% |
| gbm_belief | 306,063 | 624,627 | 39.0% / 0.7% |
| gbm_cens | 318,493 | 622,563 | 48.4% / 0.2% |
| es_cens | 405,219 | 836,935 | 59.9% / 21.0% |

Case libraries: median 30 real days per (regime, weekday) library; 11.4% of libraries fall back to the Poisson model (< 5 days).
