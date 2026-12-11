# S1-S10: results of the cluster run (2026-12-01 17:09)

Each section shows the pre-registered checks; the full tables are in each experiment's folder.

### S1 HalfCheetah

**Pre-registered:** 1/2 checks hold.

| Check | Pass | Detail |
|---|---|---|
| S1-1 hard: SIW beats the best learner | ✗ | best learner s2:single_library_td3 (726); SIW minus it -6 [-377, +364] |
| S1-2 hard: SIW beats MAP and averaging | ✓ | MAP +270 [+55, +485]; averaging +715 [+378, +1052] |

Training filter used (development rule): v2

### S1 Ant

**Pre-registered:** 1/2 checks hold.

| Check | Pass | Detail |
|---|---|---|
| S1-1 hard: SIW beats the best learner | ✓ | best learner s2:single_library_sac (1054); SIW minus it +573 [+183, +962] |
| S1-2 hard: SIW beats MAP and averaging | ✗ | MAP +21 [-167, +209]; averaging +194 [-52, +441] |

Training filter used (development rule): v2

### S2 HalfCheetah

**Pre-registered:** 1/2 checks hold.

| Check | Pass | Detail |
|---|---|---|
| S2-1 hard: SIW beats the best tuned learner | ✓ | single_library_td3 726; SIW minus it +1038 [+846, +1229] |
| S2-2 lit: no tuned learner beats SIW | ✗ | mlp_belief_sac -246 [-594, +102]; mlp_belief_td3 +724 [+420, +1028]; rnn_td3 +1302 [+812, +1792]; rnn_td3_b3 +250 [-357, +856]; single_library_sac -114 [-518, +290]; single_library_td3 +688 [+240, +1137]; varibad_ppo +3846 [+3401, +4291]; varibad_td3 +585 [+28, +1143]; varibad_td3_b3 -437 [-772, -101] |


### S2 Ant

**Pre-registered:** 2/2 checks hold.

| Check | Pass | Detail |
|---|---|---|
| S2-1 hard: SIW beats the best tuned learner | ✓ | single_library_sac 1054; SIW minus it +692 [+506, +877] |
| S2-2 easy: no tuned learner beats SIW | ✓ | mlp_belief_sac +4 [-481, +489]; mlp_belief_td3 +445 [-38, +928]; rnn_td3 +905 [+483, +1328]; single_library_sac -376 [-870, +119]; single_library_td3 +953 [+600, +1307]; varibad_ppo +1280 [+873, +1687]; varibad_td3 -348 [-936, +241] |


### S3 rev

**Pre-registered:** 1/2 checks hold.

| Check | Pass | Detail |
|---|---|---|
| S3-rev-1: averaging trapped (< 25% of the oracle) and SIW beats it | ✗ | averaging 5159, oracle 5811; SIW minus averaging +18 [-62, +98] |
| S3-rev-2: SIW reaches 80% of the oracle | ✓ | SIW 5177, oracle 5811 |


### S3 fric

**Pre-registered:** 1/1 checks hold.

| Check | Pass | Detail |
|---|---|---|
| S3-fric: SIW not worse than averaging by 3% of the oracle | ✓ | SIW minus averaging +683 [+21, +1345]; 3% of oracle 161 |


### S3 vel

**Pre-registered:** 1/1 checks hold.

| Check | Pass | Detail |
|---|---|---|
| S3-vel: SIW not beaten by the best learner | ✓ | single_library -1195; SIW minus it +720 [+282, +1158] |


### S5

**Pre-registered:** 4/5 checks hold.

| Check | Pass | Detail |
|---|---|---|
| S5-1 (primary): m5_fresh_items, cr 0.95: ours beats the best baseline | ✗ | +3.9% [-2.7%, +10.5%] |
| S5-2: m5_fresh_item_state, cr 0.95: ours beats the best baseline | ✓ | +2.7% [+1.1%, +4.3%] |
| S5-3: on both panels the lead is larger at 0.95 than at 0.7 | ✓ | m5_fresh_items: +3.9% [-2.7%, +10.5%] at 0.95, -0.0% [-2.8%, +2.5%] at 0.7; m5_fresh_item_state: +2.7% [+1.1%, +4.3%] at 0.95, -0.8% [-1.7%, +0.1%] at 0.7 |
| S5-4 (regimes): m5_fresh_items, cr 0.95: K = 4 beats K = 1 | ✓ | +6.5% [+0.2%, +12.8%] |
| S5-5 (rule): stakes non-inferior to averaging (> -1%) and beats MAP on both panels | ✓ | m5_fresh_items: vs averaging +19.2% [+12.1%, +26.1%], vs MAP +16.5% [+13.5%, +20.0%]; m5_fresh_item_state: vs averaging +4.2% [+3.6%, +4.7%], vs MAP +9.3% [+8.4%, +10.3%] |

### S6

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

### S7

(no results/s7/SUMMARY.md)

### S8

**Pre-registered:** S8-1 (median deletion ratio of our orders >= 5 on both fresh panels): ✓

- lgbm_m5_fresh_item_state: {"panel": "m5_fresh_item_state", "decisions": 5040, "deletion_ratio_median": 4.866831861821852, "deletion_ratio_mean": 5.555756754693712, "stability_jaccard_consecutive": 0.7498559670781894}
- lgbm_m5_fresh_items: {"panel": "m5_fresh_items", "decisions": 4967, "deletion_ratio_median": 3.66405755223105, "deletion_ratio_mean": 4.088675189795386, "stability_jaccard_consecutive": 0.8657613168724281}
- orders_m5_fresh_item_state: {"panel": "m5_fresh_item_state", "decisions": 98379, "deletion_ratio_median": 21.55831238773412, "deletion_ratio_mean": 128.54788100260564, "stability_jaccard_consecutive": 0.6951001777051827}
- orders_m5_fresh_items: {"panel": "m5_fresh_items", "decisions": 111289, "deletion_ratio_median": 22.283945221330818, "deletion_ratio_mean": 360.55949510957345, "stability_jaccard_consecutive": 0.5794270230715205}
- robots: {"siw_cases": {"median_ratio": 12.733575820922852, "mean_ratio": 91303.21875, "n": 9999}, "network_inputs": {"median_ratio": 1.430427074432373, "mean_ratio": 1.5179716348648071, "n": 10000}}

### S10

# S10: a clean copy of the code against the stored results

Machine: x86_64 x86_64, Python 3.12.7

- {"check": "a2", "cells": 16, "max_rel_diff": 0.5788713857573317, "median_rel_diff": 0.04028888129615625}
- {"check": "r12", "series": 1115, "ours_total_rel_diff": 0.00013757294074670005, "km_saa_total_rel_diff": 0.0, "ours_max_series_rel_diff": 0.06783596012851917, "ours_series_identical": 0.2932735426008969, "km_saa_max_series_rel_diff": 2.95139010466993e-16, "pass": true}

### S2 VariBAD reproduction check

{
 "pass": true,
 "means": {
  "rollout1": {
   "varibad_ppo": 1802.7,
   "varibad_ppo_expert": 2058.4
  },
  "rollout2": {
   "varibad_ppo": 1807.5,
   "varibad_ppo_expert": 2040.1
  }
 },
 "seeds": {
  "varibad_ppo": [
   0,
   1,
   2
  ],
  "varibad_ppo_expert": [
   0,
   1,
   2
  ]
 },
 "rule": "VariBAD rollout 2 >= 0.8 x expert rollout 2"
}

### Choices made by the pre-registered rules

- results/s1/dev/cheetah/selection.json: {
 "robot": "cheetah",
 "variant": "v2",
 "best_filter_free": "v2",
 "oracle_easy_mean": {
  "v1": 2264.6934250892355,
  "v2": 2394.8348488711727
 },
 "floor": 1991.3999999999999,
 "seeds": {
  "v1": 3,
  "v2": 3
 }
}
- results/s1/dev/ant/selection.json: {
 "robot": "ant",
 "variant": "v2",
 "best_filter_free": "v2",
 "oracle_easy_mean": {
  "v1": 2544.7639574472137,
  "v2": 2600.816478968343
 },
 "floor": 1437.0,
 "seeds": {
  "v1": 3,
  "v2": 3
 }
}
- results/s2/dev/cheetah/selected.json: {
 "mlp_belief_sac": "c1",
 "mlp_belief_td3": "c2",
 "rnn_td3": "c0",
 "single_library_sac": "c2",
 "single_library_td3": "c2",
 "varibad_td3": "c0"
}
- results/s2/dev/ant/selected.json: {
 "mlp_belief_sac": "c4",
 "mlp_belief_td3": "c2",
 "rnn_td3": "c2",
 "single_library_sac": "c4",
 "single_library_td3": "c0",
 "varibad_td3": "c2"
}

## Job status

## /shared/share_mala/ymz2108/ProtoRL/runs/20261125-120850-S_all/lists/S_cpu.0.txt

277 of 277 done; done 277


## /shared/share_mala/ymz2108/ProtoRL/runs/20261125-120850-S_all/lists/S_gpu.0.txt

791 of 793 done; FAILED 2, done 791

- FAILED   results/s6/rossmann/chronos_v0_cr0.95.csv  Compile with `TORCH_USE_CUDA_DSA` to enable device-side assertions.
- FAILED   results/s6/m5/chronos_v0_cr0.95.csv  torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 260.00 MiB. GPU 0 has a tota

