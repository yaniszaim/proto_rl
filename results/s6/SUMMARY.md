# S6: machine-learning baselines in R12's closed loop

**Pre-registered:** 1/3 checks hold.

| Check | Pass | Detail |
|---|---|---|
| S6-1: m5_fresh_items, cr 0.95: ours beats the best ML baseline | ✓ | +7.1% [+1.7%, +11.7%] (0.1 / deepar_v0) |
| S6-2: m5_fresh_item_state, cr 0.95: ours beats the best ML baseline | ✗ | -6.0% [-7.0%, -5.1%] (0.3 / deepar_v1) |
| S6-3: both fresh panels, cr 0.95: ours beats the best of all baselines (classical and ML) | ✗ | m5_fresh_items +3.9% [-3.1%, +10.5%]; m5_fresh_item_state -6.0% [-7.0%, -5.1%] |

| Panel | CR | Comparison | Temporal | 95% interval | Choice |
|---|---|---|---|---|---|
| m5_fresh_items | 0.7 | ours vs best ML baseline | -2.8% | [-5.3%, -0.4%] | 0.1 / deepar_v1 |
| m5_fresh_items | 0.7 | ours vs best of all baselines | -0.0% | [-3.1%, +2.6%] | 0.1 / aim_dec_3.0 |
| m5_fresh_items | 0.7 | ours vs LightGBM | +23.1% | [+17.1%, +28.9%] | 0.1 / lgbm_v1 |
| m5_fresh_items | 0.7 | ours vs DeepAR | -2.8% | [-5.3%, -0.4%] | 0.1 / deepar_v1 |
| m5_fresh_items | 0.7 | ours vs Chronos | +48.8% | [+45.8%, +51.9%] | 0.1 / chronos_v0 |
| m5_fresh_items | 0.7 | best ML vs best classical | +2.7% | [-0.1%, +5.3%] | deepar_v1 / aim_dec_3.0 |
| m5_fresh_items | 0.9 | ours vs best ML baseline | +0.1% | [-4.3%, +4.3%] | 0.1 / deepar_v0 |
| m5_fresh_items | 0.9 | ours vs best of all baselines | -2.1% | [-6.2%, +1.8%] | 0.1 / aim_dec_10.0 |
| m5_fresh_items | 0.9 | ours vs LightGBM | +46.1% | [+35.9%, +52.8%] | 0.1 / lgbm_v1 |
| m5_fresh_items | 0.9 | ours vs DeepAR | +0.1% | [-4.3%, +4.3%] | 0.1 / deepar_v0 |
| m5_fresh_items | 0.9 | ours vs Chronos | +64.3% | [+61.1%, +67.3%] | 0.1 / chronos_v0 |
| m5_fresh_items | 0.9 | best ML vs best classical | -2.1% | [-6.0%, +1.7%] | deepar_v0 / aim_dec_10.0 |
| m5_fresh_items | 0.95 | ours vs best ML baseline | +7.1% | [+1.7%, +11.7%] | 0.1 / deepar_v0 |
| m5_fresh_items | 0.95 | ours vs best of all baselines | +3.9% | [-3.1%, +10.5%] | 0.1 / km_saa |
| m5_fresh_items | 0.95 | ours vs LightGBM | +58.8% | [+47.7%, +65.8%] | 0.1 / lgbm_v1 |
| m5_fresh_items | 0.95 | ours vs DeepAR | +7.1% | [+1.7%, +11.7%] | 0.1 / deepar_v0 |
| m5_fresh_items | 0.95 | ours vs Chronos | +59.9% | [+55.4%, +63.4%] | 0.1 / chronos_v0 |
| m5_fresh_items | 0.95 | best ML vs best classical | -3.4% | [-13.6%, +7.1%] | deepar_v0 / km_saa |
| m5_fresh_item_state | 0.7 | ours vs best ML baseline | -7.3% | [-8.0%, -6.7%] | 0.3 / deepar_v1 |
| m5_fresh_item_state | 0.7 | ours vs best of all baselines | -7.3% | [-8.0%, -6.7%] | 0.3 / deepar_v1 |
| m5_fresh_item_state | 0.7 | ours vs LightGBM | +9.4% | [+6.3%, +12.7%] | 0.3 / lgbm_v0 |
| m5_fresh_item_state | 0.7 | ours vs DeepAR | -7.3% | [-8.0%, -6.7%] | 0.3 / deepar_v1 |
| m5_fresh_item_state | 0.7 | ours vs Chronos | +65.3% | [+64.2%, +66.3%] | 0.3 / chronos_v0 |
| m5_fresh_item_state | 0.7 | best ML vs best classical | +6.1% | [+5.1%, +7.1%] | deepar_v1 / aim_const_onl_0.1 |
| m5_fresh_item_state | 0.9 | ours vs best ML baseline | -5.1% | [-6.6%, -3.8%] | 0.1 / deepar_v1 |
| m5_fresh_item_state | 0.9 | ours vs best of all baselines | -5.1% | [-6.6%, -3.8%] | 0.1 / deepar_v1 |
| m5_fresh_item_state | 0.9 | ours vs LightGBM | +20.0% | [+16.2%, +24.1%] | 0.1 / lgbm_v1 |
| m5_fresh_item_state | 0.9 | ours vs DeepAR | -5.1% | [-6.6%, -3.8%] | 0.1 / deepar_v1 |
| m5_fresh_item_state | 0.9 | ours vs Chronos | +76.1% | [+74.5%, +77.4%] | 0.1 / chronos_v0 |
| m5_fresh_item_state | 0.9 | best ML vs best classical | +7.0% | [+5.9%, +8.1%] | deepar_v1 / aim_const_onl_0.3 |
| m5_fresh_item_state | 0.95 | ours vs best ML baseline | -6.0% | [-7.0%, -5.1%] | 0.3 / deepar_v1 |
| m5_fresh_item_state | 0.95 | ours vs best of all baselines | -6.0% | [-7.0%, -5.1%] | 0.3 / deepar_v1 |
| m5_fresh_item_state | 0.95 | ours vs LightGBM | +30.6% | [+26.4%, +35.1%] | 0.3 / lgbm_v1 |
| m5_fresh_item_state | 0.95 | ours vs DeepAR | -6.0% | [-7.0%, -5.1%] | 0.3 / deepar_v1 |
| m5_fresh_item_state | 0.95 | ours vs Chronos | +80.1% | [+78.3%, +81.7%] | 0.3 / chronos_v0 |
| m5_fresh_item_state | 0.95 | best ML vs best classical | +8.3% | [+6.6%, +10.0%] | deepar_v1 / aim_const_onl_0.3 |
| rossmann | 0.7 | ours vs best ML baseline | -3.5% | [-4.7%, -2.3%] | 0.1 / deepar_v0 |
| rossmann | 0.7 | ours vs best of all baselines | -3.5% | [-4.7%, -2.3%] | 0.1 / deepar_v0 |
| rossmann | 0.7 | ours vs LightGBM | +14.0% | [+11.6%, +16.8%] | 0.1 / lgbm_v0 |
| rossmann | 0.7 | ours vs DeepAR | -3.5% | [-4.7%, -2.3%] | 0.1 / deepar_v0 |
| rossmann | 0.7 | ours vs Chronos | +57.4% | [+55.8%, +59.1%] | 0.1 / chronos_v0 |
| rossmann | 0.7 | best ML vs best classical | +10.3% | [+9.1%, +11.4%] | deepar_v0 / aim_const_onl_0.1 |
| rossmann | 0.9 | ours vs best ML baseline | +0.8% | [-0.4%, +1.9%] | 0.3 / deepar_v0 |
| rossmann | 0.9 | ours vs best of all baselines | +15.5% | [+15.1%, +16.0%] | 0.3 / km_w14_onl |
| rossmann | 0.9 | ours vs LightGBM | +26.9% | [+24.2%, +30.2%] | 0.3 / lgbm_v0 |
| rossmann | 0.9 | ours vs DeepAR | +0.8% | [-0.4%, +1.9%] | 0.3 / deepar_v0 |
| rossmann | 0.9 | ours vs Chronos | +30.6% | [+29.8%, +31.5%] | 0.3 / chronos_v0 |
| rossmann | 0.9 | best ML vs best classical | +14.9% | [+13.8%, +15.9%] | deepar_v0 / km_w14_onl |
| rossmann | 0.95 | ours vs best ML baseline | +11.2% | [+10.1%, +12.4%] | 0.3 / deepar_v0 |
| rossmann | 0.95 | ours vs best of all baselines | +17.5% | [+16.9%, +18.0%] | 0.3 / km_w14_onl |
| rossmann | 0.95 | ours vs LightGBM | +36.8% | [+34.1%, +40.1%] | 0.3 / lgbm_v0 |
| rossmann | 0.95 | ours vs DeepAR | +11.2% | [+10.1%, +12.4%] | 0.3 / deepar_v0 |
| rossmann | 0.95 | best ML vs best classical | +7.0% | [+5.8%, +8.3%] | deepar_v0 / km_w14_onl |
| owid_countries | 0.7 | ours vs best ML baseline | -31.5% | [-45.9%, -18.9%] | 0.1 / deepar_v0 |
| owid_countries | 0.7 | ours vs best of all baselines | -28.6% | [-38.2%, -21.0%] | 0.1 / km_w7_onl |
| owid_countries | 0.7 | ours vs LightGBM | +80.6% | [+76.3%, +83.3%] | 0.1 / lgbm_v0 |
| owid_countries | 0.7 | ours vs DeepAR | -31.5% | [-45.9%, -18.9%] | 0.1 / deepar_v0 |
| owid_countries | 0.7 | ours vs Chronos | +80.9% | [+76.2%, +83.7%] | 0.1 / chronos_v0 |
| owid_countries | 0.7 | best ML vs best classical | +2.2% | [-3.4%, +8.5%] | deepar_v0 / km_w7_onl |
| owid_countries | 0.9 | ours vs best ML baseline | -14.3% | [-25.9%, -6.8%] | 0.5 / deepar_v0 |
| owid_countries | 0.9 | ours vs best of all baselines | +15.5% | [+5.0%, +25.5%] | 0.5 / km_w14 |
| owid_countries | 0.9 | ours vs LightGBM | +91.9% | [+89.2%, +93.3%] | 0.5 / lgbm_v0 |
| owid_countries | 0.9 | ours vs DeepAR | -14.3% | [-25.9%, -6.8%] | 0.5 / deepar_v0 |
| owid_countries | 0.9 | ours vs Chronos | +62.2% | [+45.8%, +74.8%] | 0.5 / chronos_v0 |
| owid_countries | 0.9 | best ML vs best classical | +26.0% | [+17.3%, +34.8%] | deepar_v0 / km_w14 |
| owid_countries | 0.95 | ours vs best ML baseline | -26.2% | [-43.0%, -13.5%] | 0.9 / deepar_v0 |
| owid_countries | 0.95 | ours vs best of all baselines | +17.1% | [-0.1%, +31.4%] | 0.9 / km_w14 |
| owid_countries | 0.95 | ours vs LightGBM | +94.0% | [+91.5%, +95.4%] | 0.9 / lgbm_v0 |
| owid_countries | 0.95 | ours vs DeepAR | -26.2% | [-43.0%, -13.5%] | 0.9 / deepar_v0 |
| owid_countries | 0.95 | ours vs Chronos | +63.4% | [+46.2%, +75.5%] | 0.9 / chronos_v0 |
| owid_countries | 0.95 | best ML vs best classical | +34.3% | [+22.5%, +45.2%] | deepar_v0 / km_w14 |
| m5 | 0.7 | ours vs best ML baseline | -2.2% | [-4.2%, +0.0%] | 0.1 / deepar_v0 |
| m5 | 0.7 | ours vs best of all baselines | -0.2% | [-3.6%, +2.3%] | 0.1 / aim_const_0.3 |
| m5 | 0.7 | ours vs LightGBM | +16.3% | [+12.5%, +20.2%] | 0.1 / lgbm_v1 |
| m5 | 0.7 | ours vs DeepAR | -2.2% | [-4.2%, +0.0%] | 0.1 / deepar_v0 |
| m5 | 0.7 | ours vs Chronos | +47.4% | [+42.9%, +50.6%] | 0.1 / chronos_v0 |
| m5 | 0.7 | best ML vs best classical | +2.0% | [-3.4%, +5.7%] | deepar_v0 / aim_const_0.3 |
| m5 | 0.9 | ours vs best ML baseline | +0.9% | [-3.1%, +6.4%] | 0.1 / deepar_v1 |
| m5 | 0.9 | ours vs best of all baselines | +0.9% | [-3.1%, +6.4%] | 0.1 / deepar_v1 |
| m5 | 0.9 | ours vs LightGBM | +36.5% | [+29.1%, +42.1%] | 0.1 / lgbm_v1 |
| m5 | 0.9 | ours vs DeepAR | +0.9% | [-3.1%, +6.4%] | 0.1 / deepar_v1 |
| m5 | 0.9 | ours vs Chronos | +62.1% | [+59.3%, +64.7%] | 0.1 / chronos_v0 |
| m5 | 0.9 | best ML vs best classical | +12.5% | [+3.3%, +18.9%] | deepar_v1 / km_saa |
| m5 | 0.95 | ours vs best ML baseline | +6.5% | [+0.5%, +12.7%] | 0.1 / deepar_v1 |
| m5 | 0.95 | ours vs best of all baselines | +11.5% | [+5.4%, +16.7%] | 0.1 / km_saa |
| m5 | 0.95 | ours vs LightGBM | +49.0% | [+39.4%, +55.4%] | 0.1 / lgbm_v0 |
| m5 | 0.95 | ours vs DeepAR | +6.5% | [+0.5%, +12.7%] | 0.1 / deepar_v1 |
| m5 | 0.95 | best ML vs best classical | +5.4% | [-8.1%, +15.3%] | deepar_v1 / km_saa |
| m5_item_state | 0.7 | ours vs best ML baseline | -8.2% | [-8.9%, -7.4%] | 0.3 / deepar_v1 |
| m5_item_state | 0.7 | ours vs best of all baselines | -8.2% | [-8.9%, -7.4%] | 0.3 / deepar_v1 |
| m5_item_state | 0.7 | ours vs LightGBM | +8.7% | [+6.2%, +12.0%] | 0.3 / lgbm_v0 |
| m5_item_state | 0.7 | ours vs DeepAR | -8.2% | [-8.9%, -7.4%] | 0.3 / deepar_v1 |
| m5_item_state | 0.7 | ours vs Chronos | +66.5% | [+65.4%, +67.5%] | 0.3 / chronos_v0 |
| m5_item_state | 0.7 | best ML vs best classical | +7.9% | [+6.6%, +9.2%] | deepar_v1 / aim_const_onl_0.1 |
| m5_item_state | 0.9 | ours vs best ML baseline | -7.4% | [-9.2%, -5.7%] | 0.1 / deepar_v1 |
| m5_item_state | 0.9 | ours vs best of all baselines | -7.4% | [-9.2%, -5.7%] | 0.1 / deepar_v1 |
| m5_item_state | 0.9 | ours vs LightGBM | +17.1% | [+14.5%, +20.3%] | 0.1 / lgbm_v1 |
| m5_item_state | 0.9 | ours vs DeepAR | -7.4% | [-9.2%, -5.7%] | 0.1 / deepar_v1 |
| m5_item_state | 0.9 | ours vs Chronos | +77.5% | [+76.0%, +78.8%] | 0.1 / chronos_v0 |
| m5_item_state | 0.9 | best ML vs best classical | +9.1% | [+7.9%, +10.4%] | deepar_v1 / aim_const_onl_0.3 |
| m5_item_state | 0.95 | ours vs best ML baseline | -6.9% | [-9.1%, -5.1%] | 0.1 / deepar_v1 |
| m5_item_state | 0.95 | ours vs best of all baselines | -6.9% | [-9.1%, -5.1%] | 0.1 / deepar_v1 |
| m5_item_state | 0.95 | ours vs LightGBM | +28.0% | [+25.1%, +31.2%] | 0.1 / lgbm_v1 |
| m5_item_state | 0.95 | ours vs DeepAR | -6.9% | [-9.1%, -5.1%] | 0.1 / deepar_v1 |
| m5_item_state | 0.95 | ours vs Chronos | +80.9% | [+79.2%, +82.3%] | 0.1 / chronos_v0 |
| m5_item_state | 0.95 | best ML vs best classical | +9.8% | [+8.1%, +11.7%] | deepar_v1 / aim_const_onl_0.3 |
| m5_store_dept | 0.7 | ours vs best ML baseline | -1.4% | [-4.0%, +0.6%] | 0.1 / deepar_v1 |
| m5_store_dept | 0.7 | ours vs best of all baselines | -1.4% | [-4.0%, +0.6%] | 0.1 / deepar_v1 |
| m5_store_dept | 0.7 | ours vs LightGBM | +47.1% | [+30.9%, +60.7%] | 0.1 / lgbm_v0 |
| m5_store_dept | 0.7 | ours vs DeepAR | -1.4% | [-4.0%, +0.6%] | 0.1 / deepar_v1 |
| m5_store_dept | 0.7 | ours vs Chronos | +79.3% | [+74.5%, +82.6%] | 0.1 / chronos_v0 |
| m5_store_dept | 0.7 | best ML vs best classical | +3.9% | [+1.2%, +7.3%] | deepar_v1 / aim_const_onl_0.1 |
| m5_store_dept | 0.9 | ours vs best ML baseline | +1.9% | [-1.9%, +5.3%] | 0.3 / deepar_v1 |
| m5_store_dept | 0.9 | ours vs best of all baselines | +6.0% | [+1.7%, +9.4%] | 0.3 / aim_const_onl_0.1 |
| m5_store_dept | 0.9 | ours vs LightGBM | +63.0% | [+40.8%, +75.6%] | 0.3 / lgbm_v0 |
| m5_store_dept | 0.9 | ours vs DeepAR | +1.9% | [-1.9%, +5.3%] | 0.3 / deepar_v1 |
| m5_store_dept | 0.9 | ours vs Chronos | +47.7% | [+30.2%, +63.8%] | 0.3 / chronos_v0 |
| m5_store_dept | 0.9 | best ML vs best classical | +4.2% | [+1.3%, +7.2%] | deepar_v1 / aim_const_onl_0.1 |
| m5_store_dept | 0.95 | ours vs best ML baseline | +5.6% | [+2.1%, +8.2%] | 0.3 / deepar_v0 |
| m5_store_dept | 0.95 | ours vs best of all baselines | +9.1% | [+5.0%, +12.4%] | 0.3 / aim_const_onl_0.3 |
| m5_store_dept | 0.95 | ours vs LightGBM | +73.0% | [+53.2%, +83.4%] | 0.3 / lgbm_v0 |
| m5_store_dept | 0.95 | ours vs DeepAR | +5.6% | [+2.1%, +8.2%] | 0.3 / deepar_v0 |
| m5_store_dept | 0.95 | ours vs Chronos | +35.6% | [+32.8%, +38.3%] | 0.3 / chronos_v0 |
| m5_store_dept | 0.95 | best ML vs best classical | +3.8% | [+0.0%, +7.1%] | deepar_v0 / aim_const_onl_0.3 |
