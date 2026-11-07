# R8: every method tuned in hindsight (critical ratio 0.7)

Cost reduction of R5c with alpha chosen on the evaluation data against the best baseline variant chosen the same way (positive = ours cheaper); 95% interval: bootstrap over series.

| Dataset | Setting | Our alpha | Best baseline | Cost reduction | 95% interval | Series better |
|---|---|---|---|---|---|---|
| owid_countries | unc | 0.3 | mw7_adj | -35.2% | [-45.0%, -24.2%] | 6/55 |
| owid_countries | cens | 0.3 | km_w7_onl | -25.3% | [-41.4%, -14.3%] | 7/55 |
| rossmann | unc | 0.1 | es_0.7_adj | -3.5% | [-3.9%, -3.0%] | 386/1115 |
| rossmann | cens | 0.1 | aim_const_onl_0.1 | +4.9% | [+4.3%, +5.5%] | 835/1115 |
