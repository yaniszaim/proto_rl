# R5f: uncensored newsvendor against adaptive baselines tuned in hindsight (critical ratio 0.7)

Cost reduction of R5c (K = 4, uncensored) relative to each baseline family's best variant (positive = ours cheaper); 95% interval: bootstrap over series.

| Dataset | Baseline | Variant | Cost reduction | 95% interval | Series better |
|---|---|---|---|---|---|
| owid_countries | moving window, as published (sqrt T) | mwsqrt_adj | +15.4% | [+3.8%, +25.9%] | 46/55 |
| owid_countries | moving window, length tuned in hindsight | mw7_adj | -35.2% | [-45.0%, -24.2%] | 6/55 |
| owid_countries | exponential smoothing, tuned in hindsight | es_0.5_adj | -30.0% | [-36.7%, -22.1%] | 6/55 |
| owid_countries | quantile tracking (AIM rule), tuned in hindsight | track_const_adj_3.0 | +10.8% | [+1.5%, +19.2%] | 40/55 |
| owid_countries | best of all, tuned in hindsight | mw7_adj | -35.2% | [-45.0%, -24.2%] | 6/55 |
| rossmann | moving window, as published (sqrt T) | mwsqrt_adj | +14.4% | [+14.0%, +14.9%] | 1083/1115 |
| rossmann | moving window, length tuned in hindsight | mw14_adj | +12.9% | [+12.4%, +13.3%] | 1063/1115 |
| rossmann | exponential smoothing, tuned in hindsight | es_0.7_adj | -4.4% | [-4.8%, -3.9%] | 304/1115 |
| rossmann | quantile tracking (AIM rule), tuned in hindsight | track_const_adj_0.1 | +9.6% | [+9.1%, +10.0%] | 1031/1115 |
| rossmann | best of all, tuned in hindsight | es_0.7_adj | -4.4% | [-4.8%, -3.9%] | 304/1115 |
| m5 | moving window, as published (sqrt T) | mwsqrt_adj | -8.5% | [-13.3%, -4.9%] | 127/600 |
| m5 | moving window, length tuned in hindsight | mw28_adj | -9.5% | [-14.3%, -6.0%] | 101/600 |
| m5 | exponential smoothing, tuned in hindsight | es_0.1 | -7.6% | [-11.8%, -4.4%] | 127/600 |
| m5 | quantile tracking (AIM rule), tuned in hindsight | track_const_adj_0.3 | -6.8% | [-10.1%, -4.2%] | 152/600 |
| m5 | best of all, tuned in hindsight | mw28_adj | -9.5% | [-14.3%, -6.0%] | 101/600 |
