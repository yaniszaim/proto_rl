# S2 confirmation, ant: tuned baselines and VariBAD against SIW (seeds 110-119)

**Pre-registered:** 2/2 checks hold.

| Check | Pass | Detail |
|---|---|---|
| S2-1 hard: SIW beats the best tuned learner | ✓ | single_library_sac 1054; SIW minus it +692 [+506, +877] |
| S2-2 easy: no tuned learner beats SIW | ✓ | mlp_belief_sac +4 [-481, +489]; mlp_belief_td3 +445 [-38, +928]; rnn_td3 +905 [+483, +1328]; single_library_sac -376 [-870, +119]; single_library_td3 +953 [+600, +1307]; varibad_ppo +1280 [+873, +1687]; varibad_td3 -348 [-936, +241] |

## hard

```
learner  mlp_belief_sac  mlp_belief_td3  rnn_td3  single_library_sac  single_library_td3  varibad_ppo  varibad_td3
seed                                                                                                              
110              1237.0           973.0    979.0              1217.0             -1786.0        953.0        970.0
111               974.0           991.0    955.0              1062.0              1018.0        976.0        787.0
112               926.0          1103.0    955.0              1043.0               613.0        927.0        965.0
113               929.0           922.0    926.0               967.0               932.0        858.0        957.0
114              1067.0           969.0    978.0              1137.0               974.0        467.0        963.0
115               963.0           970.0    969.0               997.0               640.0        970.0        961.0
116               896.0           923.0    975.0               969.0              1030.0        973.0        970.0
117               978.0           853.0    969.0              1021.0             -2505.0        942.0        971.0
118               973.0           974.0    963.0              1019.0               981.0        475.0        964.0
119               951.0           821.0    963.0              1110.0               792.0        913.0        967.0

learner
mlp_belief_sac         989.0
mlp_belief_td3         950.0
rnn_td3                963.0
single_library_sac    1054.0
single_library_td3     269.0
varibad_ppo            845.0
varibad_td3            947.0
```

- SIW (labelled, A1/A2's method) 1746; minus mlp_belief_sac: +756 [+551, +961]
- SIW (labelled, A1/A2's method) 1746; minus mlp_belief_td3: +796 [+626, +965]
- SIW (labelled, A1/A2's method) 1746; minus rnn_td3: +782 [+604, +961]
- SIW (labelled, A1/A2's method) 1746; minus single_library_sac: +692 [+506, +877]
- SIW (labelled, A1/A2's method) 1746; minus single_library_td3: +1477 [+621, +2333]
- SIW (labelled, A1/A2's method) 1746; minus varibad_ppo: +900 [+626, +1174]
- SIW (labelled, A1/A2's method) 1746; minus varibad_td3: +798 [+618, +979]

## easy

```
learner  mlp_belief_sac  mlp_belief_td3  rnn_td3  single_library_sac  single_library_td3  varibad_ppo  varibad_td3
seed                                                                                                              
110              3055.0          2511.0   1484.0              3480.0              1343.0       1222.0       3081.0
111              2686.0          1877.0   1294.0              2861.0              1221.0       1088.0       1955.0
112              3089.0          2615.0   1655.0              2047.0              2661.0        989.0       2667.0
113              1874.0           990.0   1797.0              3856.0              1218.0       1127.0       1917.0
114              3059.0          2535.0    995.0              3120.0              1912.0       1470.0       3183.0
115              2927.0          2283.0   1052.0              2554.0              1578.0        993.0       4110.0
116              1128.0          1461.0   2739.0              2771.0               992.0       1061.0       3348.0
117              2085.0          2114.0   1384.0              2804.0              1731.0        990.0       3752.0
118              2765.0          1389.0   1426.0              3568.0              1024.0        992.0       3107.0
119              2654.0          3134.0   2480.0              2055.0              2150.0       2630.0       1717.0

learner
mlp_belief_sac        2532.0
mlp_belief_td3        2091.0
rnn_td3               1631.0
single_library_sac    2912.0
single_library_td3    1583.0
varibad_ppo           1256.0
varibad_td3           2884.0
```

- SIW (labelled, A1/A2's method) 2536; minus mlp_belief_sac: +4 [-481, +489]
- SIW (labelled, A1/A2's method) 2536; minus mlp_belief_td3: +445 [-38, +928]
- SIW (labelled, A1/A2's method) 2536; minus rnn_td3: +905 [+483, +1328]
- SIW (labelled, A1/A2's method) 2536; minus single_library_sac: -376 [-870, +119]
- SIW (labelled, A1/A2's method) 2536; minus single_library_td3: +953 [+600, +1307]
- SIW (labelled, A1/A2's method) 2536; minus varibad_ppo: +1280 [+873, +1687]
- SIW (labelled, A1/A2's method) 2536; minus varibad_td3: -348 [-936, +241]

VariBAD reproduction check: {'pass': True, 'means': {'rollout1': {'varibad_ppo': 1802.7, 'varibad_ppo_expert': 2058.4}, 'rollout2': {'varibad_ppo': 1807.5, 'varibad_ppo_expert': 2040.1}}, 'seeds': {'varibad_ppo': [0, 1, 2], 'varibad_ppo_expert': [0, 1, 2]}, 'rule': 'VariBAD rollout 2 >= 0.8 x expert rollout 2'}
