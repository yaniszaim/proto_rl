# R8b: variants chosen on 30% of the series, compared on the other 70% (critical ratio 0.7)

| Dataset | Setting | Our alpha | Baselines' variant | Cost reduction (split 0) | 95% interval | Series better | Range over 20 splits |
|---|---|---|---|---|---|---|---|
| owid_countries | unc | 0.3 | mw7_adj | -36.4% | [-48.0%, -23.2%] | 5/39 | -44.5% to -22.6% |
| owid_countries | cens | 0.3 | km_w7_onl | -23.9% | [-41.9%, -11.7%] | 5/39 | -35.6% to -19.7% |
| rossmann | unc | 0.1 | es_0.7_adj | -3.4% | [-3.9%, -2.8%] | 278/781 | -3.9% to -3.2% |
| rossmann | cens | 0.1 | aim_const_onl_0.1 | +5.0% | [+4.3%, +5.8%] | 597/781 | +4.3% to +5.1% |
