# R5: non-stationary newsvendor benchmark (public datasets, published methods)

Cost reduction of ours (regime-aware case-based) relative to each method; positive = ours cheaper. The best published method is the cheapest of SAA, moving window (Keskin et al. 2023), shrinking window (An et al. 2025) and NSAA (Chen et al. 2025), each raw or weekday-adjusted, chosen on the evaluation data itself (in its favour).

| Dataset | CR | Baseline | Cost reduction | 95% interval | Series better |
|---|---|---|---|---|---|
| ili | 0.5 | mw_adj (best published) | +4.2% | [-47.3%, +28.7%] | 1/1 |
| ili | 0.5 | nsaa | +50.4% | [+33.5%, +58.6%] | 1/1 |
| ili | 0.5 | nsaa_adj | +50.1% | [+33.7%, +58.3%] | 1/1 |
| ili | 0.5 | saa_adj | +51.9% | [+36.1%, +59.1%] | 1/1 |
| ili | 0.5 | mw_adj (best published) | +4.2% | [-45.6%, +30.2%] | 1/1 |
| ili | 0.5 | es | -40.0% | [-106.9%, -6.0%] | 0/1 |
| ili | 0.5 | mw_adj_hindsight | -121.5% | [-209.1%, -73.1%] | 0/1 |
| ili | 0.7 | mw_adj (best published) | -0.2% | [-68.4%, +31.2%] | 0/1 |
| ili | 0.7 | nsaa | +52.8% | [+26.0%, +64.9%] | 1/1 |
| ili | 0.7 | nsaa_adj | +52.3% | [+26.6%, +64.9%] | 1/1 |
| ili | 0.7 | saa_adj | +54.2% | [+27.1%, +65.3%] | 1/1 |
| ili | 0.7 | mw_adj (best published) | -0.2% | [-73.3%, +32.0%] | 0/1 |
| ili | 0.7 | es | -49.6% | [-128.4%, -5.8%] | 0/1 |
| ili | 0.7 | mw_adj_hindsight | -138.1% | [-251.1%, -68.3%] | 0/1 |
| ili | 0.9 | mw_adj (best published) | +2.4% | [-59.7%, +34.4%] | 1/1 |
| ili | 0.9 | nsaa | +71.0% | [+50.9%, +81.2%] | 1/1 |
| ili | 0.9 | nsaa_adj | +70.8% | [+51.5%, +81.2%] | 1/1 |
| ili | 0.9 | saa_adj | +70.9% | [+49.0%, +81.0%] | 1/1 |
| ili | 0.9 | mw_adj (best published) | +2.4% | [-67.5%, +35.4%] | 1/1 |
| ili | 0.9 | es | -29.5% | [-123.1%, +20.6%] | 0/1 |
| ili | 0.9 | mw_adj_hindsight | -156.4% | [-267.1%, -77.4%] | 0/1 |

Total cost after burn-in (scaled demand):

```
critical_ratio                0.5    0.7    0.9
dataset method                                 
ili     es                   56.8   88.2  162.1
        es_hindsight         36.1   55.9   95.7
        mw                   85.5  134.8  223.0
        mw_adj               83.1  131.6  215.0
        mw_adj_hindsight     35.9   55.4   81.9
        mw_hindsight         40.0   63.2   95.6
        nsaa                160.5  279.4  723.9
        nsaa_adj            159.4  276.5  719.6
        nsaa_adj_hindsight   43.2   66.4  112.5
        nsaa_hindsight       47.4   73.4  128.1
        ours                 79.6  131.9  209.9
        saa                 166.3  290.0  725.0
        saa_adj             165.4  288.2  722.4
        sw                   88.1  168.9  327.5
        sw_adj               85.0  166.9  313.5
```

Datasets: {"ili": {"n_series": 1, "mean_length": 1008.0, "nsaa_restarts_mean": 1.0, "hindsight_choice": {"mw_hindsight@0.5": 7, "mw_hindsight@0.7": 7, "mw_hindsight@0.9": 7, "mw_adj_hindsight@0.5": 7, "mw_adj_hindsight@0.7": 7, "mw_adj_hindsight@0.9": 7, "nsaa_hindsight@0.5": 0.25, "nsaa_hindsight@0.7": 0.25, "nsaa_hindsight@0.9": 0.25, "nsaa_adj_hindsight@0.5": 0.25, "nsaa_adj_hindsight@0.7": 0.25, "nsaa_adj_hindsight@0.9": 0.25, "es_hindsight@0.5": 0.3, "es_hindsight@0.7": 0.3, "es_hindsight@0.9": 0.3}}}
