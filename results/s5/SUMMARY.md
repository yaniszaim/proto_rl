# R12: censored newsvendor at high service levels (equal information)

| Dataset | CR | Comparison | Temporal (primary) | 95% interval | Series better | Choice | R8b (30%) | R8b interval | 20 splits | Hindsight |
|---|---|---|---|---|---|---|---|---|---|---|
| m5_fresh_items | 0.7 | ours vs best baseline | -0.0% | [-2.8%, +2.5%] | 317/600 | 0.1 / aim_dec_3.0 | -3.9% | [-7.9%, +0.1%] | -4.9% to -0.7% | -3.8% |
| m5_fresh_items | 0.9 | ours vs best baseline | -2.1% | [-6.1%, +1.7%] | 405/600 | 0.1 / aim_dec_10.0 | -6.6% | [-11.8%, -0.6%] | -7.0% to -2.2% | -5.4% |
| m5_fresh_items | 0.95 | ours vs best baseline | +3.9% | [-2.7%, +10.5%] | 502/600 | 0.1 / km_saa | -7.7% | [-13.7%, -0.7%] | -8.9% to +2.4% | -6.9% |
| m5_fresh_items | 0.95 | K=4 vs K=1 (regimes) | +6.5% | [+0.2%, +12.8%] | 299/600 | 0.1 / 0.1 | +3.5% | [-0.6%, +7.7%] | -0.0% to +4.1% | +2.7% |
| m5_fresh_items | 0.95 | stakes vs averaging | +19.2% | [+12.1%, +26.1%] | 531/600 | 0.1 / 0.3 | +17.4% | [+10.4%, +23.3%] | +11.5% to +18.0% | +15.2% |
| m5_fresh_items | 0.95 | stakes vs MAP | +16.5% | [+13.5%, +20.0%] | 572/600 | 0.1 / 0.1 | +18.8% | [+16.4%, +20.6%] | +16.8% to +19.1% | +18.2% |
| m5_fresh_items | 0.95 | averaging vs best baseline | -18.9% | [-37.2%, -3.8%] | 295/600 | 0.3 / km_saa | -30.3% | [-45.3%, -15.3%] | -32.2% to -14.1% | -26.0% |
| m5_fresh_item_state | 0.7 | ours vs best baseline | -0.8% | [-1.7%, +0.1%] | 163/600 | 0.3 / aim_const_onl_0.1 | -0.5% | [-1.3%, +0.3%] | -1.0% to -0.2% | -0.4% |
| m5_fresh_item_state | 0.9 | ours vs best baseline | +2.2% | [+1.0%, +3.3%] | 457/600 | 0.1 / aim_const_onl_0.3 | +2.3% | [+0.8%, +3.5%] | +0.8% to +2.6% | +2.1% |
| m5_fresh_item_state | 0.95 | ours vs best baseline | +2.7% | [+1.1%, +4.3%] | 332/600 | 0.3 / aim_const_onl_0.3 | +4.1% | [+1.8%, +6.1%] | +2.8% to +4.1% | +3.9% |
| m5_fresh_item_state | 0.95 | K=4 vs K=1 (regimes) | -0.1% | [-0.7%, +0.4%] | 303/600 | 0.3 / 0.3 | -0.2% | [-1.9%, +1.1%] | -0.8% to +0.4% | -0.2% |
| m5_fresh_item_state | 0.95 | stakes vs averaging | +4.2% | [+3.6%, +4.7%] | 478/600 | 0.3 / 0.3 | +4.6% | [+3.1%, +5.8%] | +3.6% to +4.8% | +4.4% |
| m5_fresh_item_state | 0.95 | stakes vs MAP | +9.3% | [+8.4%, +10.3%] | 543/600 | 0.3 / 0.3 | +9.1% | [+8.2%, +10.0%] | +8.6% to +9.6% | +9.0% |
| m5_fresh_item_state | 0.95 | averaging vs best baseline | -1.5% | [-3.4%, +0.3%] | 250/600 | 0.3 / aim_const_onl_0.3 | -0.5% | [-2.4%, +1.4%] | -1.6% to -0.2% | -0.5% |
