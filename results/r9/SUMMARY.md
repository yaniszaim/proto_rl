# R9: R5c with online weekday offsets (v2) on fresh M5 panels (critical ratio 0.7)

| Dataset | Setting | Comparison | Variant | Cost reduction | 95% interval | Series better |
|---|---|---|---|---|---|---|
| m5_store_dept | unc | v2 vs best published, as specified | pub_mw_adj | +8.9% | [+5.9%, +12.3%] | 52/70 |
| m5_store_dept | unc | v2 vs best of all, tuned in hindsight | unc_es_0.3_adj | +0.5% | [-1.6%, +2.1%] | 44/70 |
| m5_store_dept | unc | v2 vs v1 (online offsets) | v1_K4_a0.3_unc | +6.1% | [+5.2%, +7.0%] | 69/70 |
| m5_store_dept | unc | v2 K4 vs K1 (regimes) | v2_K1_a0.3_unc | +1.3% | [+0.3%, +2.7%] | 48/70 |
| m5_store_dept | unc | v2 vs best, both tuned on other series | v2_K4_a0.1_unc vs unc_es_0.3_adj | +1.8% | [-2.0%, +4.4%] | 43/49 |
| m5_store_dept | cens | v2 vs best published, as specified | cens_km_mw_onl | +2.4% | [-2.1%, +5.4%] | 40/70 |
| m5_store_dept | cens | v2 vs best of all, tuned in hindsight | cens_aim_const_onl_0.1 | -1.6% | [-5.3%, +1.1%] | 31/70 |
| m5_store_dept | cens | v2 vs v1 (online offsets) | v1_K4_a0.3_cens | +4.5% | [+3.2%, +5.7%] | 61/70 |
| m5_store_dept | cens | v2 K4 vs K1 (regimes) | v2_K1_a0.3_cens | -1.7% | [-2.5%, -1.0%] | 9/70 |
| m5_store_dept | cens | v2 vs best, both tuned on other series | v2_K4_a0.1_cens vs cens_aim_const_onl_0.1 | +1.2% | [-4.1%, +5.3%] | 36/49 |
| m5_item_state | unc | v2 vs best published, as specified | pub_sw_adj | +6.2% | [+5.2%, +7.2%] | 373/600 |
| m5_item_state | unc | v2 vs best of all, tuned in hindsight | unc_es_0.2_adj | +2.0% | [+1.3%, +2.9%] | 260/600 |
| m5_item_state | unc | v2 vs v1 (online offsets) | v1_K4_a0.3_unc | +6.2% | [+5.8%, +6.6%] | 590/600 |
| m5_item_state | unc | v2 K4 vs K1 (regimes) | v2_K1_a0.3_unc | +0.8% | [+0.6%, +1.0%] | 364/600 |
| m5_item_state | unc | v2 vs best, both tuned on other series | v2_K4_a0.1_unc vs unc_es_0.2_adj | +3.8% | [+3.0%, +4.7%] | 349/420 |
| m5_item_state | cens | v2 vs best published, as specified | cens_km_saa_onl | +19.3% | [+17.7%, +20.9%] | 522/600 |
| m5_item_state | cens | v2 vs best of all, tuned in hindsight | cens_aim_const_onl_0.1 | +0.2% | [-0.6%, +1.2%] | 177/600 |
| m5_item_state | cens | v2 vs v1 (online offsets) | v1_K4_a0.3_cens | +4.9% | [+4.6%, +5.3%] | 560/600 |
| m5_item_state | cens | v2 K4 vs K1 (regimes) | v2_K1_a0.3_cens | -1.0% | [-1.3%, -0.7%] | 127/600 |
| m5_item_state | cens | v2 vs best, both tuned on other series | v2_K4_a0.1_cens vs cens_aim_const_onl_0.1 | -0.5% | [-1.5%, +0.5%] | 177/420 |
