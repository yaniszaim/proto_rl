# R5: non-stationary newsvendor benchmark (public datasets, published methods)

Cost reduction of ours (regime-aware case-based) relative to each method; positive = ours cheaper. The best published method is the cheapest of SAA, moving window (Keskin et al. 2023), shrinking window (An et al. 2025) and NSAA (Chen et al. 2025), each raw or weekday-adjusted, chosen on the evaluation data itself (in its favour).

| Dataset | CR | Baseline | Cost reduction | 95% interval | Series better |
|---|---|---|---|---|---|
| covid | 0.5 | mw_adj (best published) | -25.6% | [-56.5%, +1.3%] | 0/1 |
| covid | 0.5 | nsaa | +55.4% | [+50.0%, +61.7%] | 1/1 |
| covid | 0.5 | nsaa_adj | +43.5% | [+35.3%, +53.4%] | 1/1 |
| covid | 0.5 | saa_adj | +50.5% | [+42.7%, +57.7%] | 1/1 |
| covid | 0.5 | mw_adj (best published) | -25.6% | [-58.7%, +0.6%] | 0/1 |
| covid | 0.5 | es | +25.3% | [+8.6%, +39.9%] | 1/1 |
| covid | 0.5 | mw_adj_hindsight | -104.6% | [-146.4%, -68.9%] | 0/1 |
| covid | 0.7 | mw_adj (best published) | -42.3% | [-81.5%, -8.9%] | 0/1 |
| covid | 0.7 | nsaa | +53.9% | [+46.1%, +62.2%] | 1/1 |
| covid | 0.7 | nsaa_adj | +38.6% | [+29.2%, +49.7%] | 1/1 |
| covid | 0.7 | saa_adj | +46.0% | [+34.3%, +55.8%] | 1/1 |
| covid | 0.7 | mw_adj (best published) | -42.3% | [-80.9%, -10.2%] | 0/1 |
| covid | 0.7 | es | +11.0% | [-15.1%, +33.3%] | 1/1 |
| covid | 0.7 | mw_adj_hindsight | -132.8% | [-196.5%, -82.0%] | 0/1 |
| covid | 0.9 | sw_adj (best published) | -111.9% | [-191.9%, -53.2%] | 0/1 |
| covid | 0.9 | nsaa | +37.6% | [+25.1%, +51.2%] | 1/1 |
| covid | 0.9 | nsaa_adj | +21.8% | [+8.3%, +35.7%] | 1/1 |
| covid | 0.9 | saa_adj | +24.1% | [+9.3%, +37.3%] | 1/1 |
| covid | 0.9 | mw_adj | -109.9% | [-182.4%, -42.2%] | 0/1 |
| covid | 0.9 | es | -8.7% | [-53.4%, +27.6%] | 0/1 |
| covid | 0.9 | mw_adj_hindsight | -249.7% | [-374.9%, -137.9%] | 0/1 |

Total cost after burn-in (scaled demand):

```
critical_ratio                 0.5     0.7     0.9
dataset method                                    
covid   es                  1558.2  2102.6  3547.5
        es_hindsight        1478.9  1961.4  2815.5
        mw                  1517.1  2157.7  2963.2
        mw_adj               926.7  1315.2  1836.2
        mw_adj_hindsight     568.7   803.7  1102.3
        mw_hindsight        1401.6  1758.4  2180.5
        nsaa                2609.0  4060.0  6177.6
        nsaa_adj            2060.9  3048.0  4931.7
        nsaa_adj_hindsight   680.2   983.1  1583.9
        nsaa_hindsight      1581.7  2127.0  3041.6
        ours                1163.5  1871.4  3854.9
        saa                 2609.0  4060.0  6177.6
        saa_adj             2348.6  3467.9  5077.3
        sw                  1843.1  2265.7  2995.1
        sw_adj               948.5  1348.3  1819.5
```

Datasets: {"covid": {"n_series": 1, "mean_length": 833.0, "nsaa_restarts_mean": 0.0, "hindsight_choice": {"mw_hindsight@0.5": 7, "mw_hindsight@0.7": 7, "mw_hindsight@0.9": 7, "mw_adj_hindsight@0.5": 7, "mw_adj_hindsight@0.7": 7, "mw_adj_hindsight@0.9": 7, "nsaa_hindsight@0.5": 0.25, "nsaa_hindsight@0.7": 0.25, "nsaa_hindsight@0.9": 0.25, "nsaa_adj_hindsight@0.5": 0.25, "nsaa_adj_hindsight@0.7": 0.25, "nsaa_adj_hindsight@0.9": 0.25, "es_hindsight@0.5": 0.3, "es_hindsight@0.7": 0.2, "es_hindsight@0.9": 0.2}}}
