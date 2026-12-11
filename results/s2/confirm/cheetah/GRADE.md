# S2 confirmation, cheetah: tuned baselines and VariBAD against SIW (seeds 110-119)

**Pre-registered:** 1/2 checks hold.

| Check | Pass | Detail |
|---|---|---|
| S2-1 hard: SIW beats the best tuned learner | ✓ | single_library_td3 726; SIW minus it +1038 [+846, +1229] |
| S2-2 lit: no tuned learner beats SIW | ✗ | mlp_belief_sac -246 [-594, +102]; mlp_belief_td3 +724 [+420, +1028]; rnn_td3 +1302 [+812, +1792]; rnn_td3_b3 +250 [-357, +856]; single_library_sac -114 [-518, +290]; single_library_td3 +688 [+240, +1137]; varibad_ppo +3846 [+3401, +4291]; varibad_td3 +585 [+28, +1143]; varibad_td3_b3 -437 [-772, -101] |

## hard

```
learner  mlp_belief_sac  mlp_belief_td3  rnn_td3  rnn_td3_b3  single_library_sac  single_library_td3  varibad_ppo  varibad_td3  varibad_td3_b3
seed                                                                                                                                          
110               525.0           416.0    644.0       489.0               672.0               755.0       -502.0       -114.0            17.0
111               754.0           732.0    632.0       351.0              -211.0               833.0       -568.0       -106.0           -50.0
112               884.0           597.0    401.0       685.0               779.0               550.0       -676.0       -275.0           -37.0
113               809.0           787.0    615.0       -79.0               715.0               678.0       -469.0        -98.0           -39.0
114               502.0           614.0     22.0       563.0              1062.0               477.0       -540.0        -44.0           -32.0
115               427.0           324.0    600.0       571.0               993.0               810.0       -735.0        -54.0           -46.0
116               764.0           712.0    748.0       608.0               935.0               652.0       -457.0       -197.0           -18.0
117               200.0           867.0    402.0      1048.0               266.0               891.0       -626.0       -130.0           352.0
118               333.0           657.0    619.0       340.0               802.0               715.0          NaN        -27.0           -49.0
119               844.0           608.0    543.0       741.0               749.0               901.0       -484.0       -142.0           -81.0

learner
mlp_belief_sac        604.0
mlp_belief_td3        632.0
rnn_td3               523.0
rnn_td3_b3            532.0
single_library_sac    676.0
single_library_td3    726.0
varibad_ppo          -562.0
varibad_td3          -119.0
varibad_td3_b3          2.0
```

- SIW (labelled, A1/A2's method) 1764; minus mlp_belief_sac: +1160 [+793, +1526]
- SIW (labelled, A1/A2's method) 1764; minus mlp_belief_td3: +1132 [+915, +1349]
- SIW (labelled, A1/A2's method) 1764; minus rnn_td3: +1241 [+970, +1512]
- SIW (labelled, A1/A2's method) 1764; minus rnn_td3_b3: +1232 [+958, +1506]
- SIW (labelled, A1/A2's method) 1764; minus single_library_sac: +1088 [+708, +1468]
- SIW (labelled, A1/A2's method) 1764; minus single_library_td3: +1038 [+846, +1229]
- SIW (labelled, A1/A2's method) 1764; minus varibad_ppo: +2278 [+2022, +2535]
- SIW (labelled, A1/A2's method) 1764; minus varibad_td3: +1882 [+1683, +2082]
- SIW (labelled, A1/A2's method) 1764; minus varibad_td3_b3: +1762 [+1571, +1953]

## lit

```
learner  mlp_belief_sac  mlp_belief_td3  rnn_td3  rnn_td3_b3  single_library_sac  single_library_td3  varibad_ppo  varibad_td3  varibad_td3_b3
seed                                                                                                                                          
110              3371.0          2393.0   1132.0      1462.0              3271.0              2331.0       -501.0       2980.0          4017.0
111              4071.0          2674.0   2809.0      3601.0              3130.0              2800.0          NaN       3096.0          3934.0
112              3721.0          2830.0   1485.0      2760.0              3434.0              2404.0       -425.0       3262.0          4005.0
113              3456.0          2140.0   2848.0      3309.0              3556.0              2126.0          NaN       2670.0          3695.0
114              3220.0          2991.0   2019.0      3564.0              3945.0              2996.0       -422.0       3171.0          3877.0
115              3778.0          2796.0   2413.0      3605.0              3308.0              3153.0       -492.0       2601.0          3405.0
116              3743.0          2579.0   1507.0      3378.0              3495.0              3185.0       -492.0       3020.0          3830.0
117              3427.0          2667.0   1658.0      2721.0              3184.0              1609.0       -420.0       1190.0          3170.0
118              3825.0          3020.0   2393.0      3182.0              3676.0              3399.0       -415.0       3031.0          4347.0
119              3430.0          2248.0   2296.0      3500.0              3719.0              2693.0       -477.0       2705.0          3667.0

learner
mlp_belief_sac        3604.0
mlp_belief_td3        2634.0
rnn_td3               2056.0
rnn_td3_b3            3108.0
single_library_sac    3472.0
single_library_td3    2670.0
varibad_ppo           -455.0
varibad_td3           2773.0
varibad_td3_b3        3795.0
```

- SIW (labelled, A1/A2's method) 3358; minus mlp_belief_sac: -246 [-594, +102]
- SIW (labelled, A1/A2's method) 3358; minus mlp_belief_td3: +724 [+420, +1028]
- SIW (labelled, A1/A2's method) 3358; minus rnn_td3: +1302 [+812, +1792]
- SIW (labelled, A1/A2's method) 3358; minus rnn_td3_b3: +250 [-357, +856]
- SIW (labelled, A1/A2's method) 3358; minus single_library_sac: -114 [-518, +290]
- SIW (labelled, A1/A2's method) 3358; minus single_library_td3: +688 [+240, +1137]
- SIW (labelled, A1/A2's method) 3358; minus varibad_ppo: +3846 [+3401, +4291]
- SIW (labelled, A1/A2's method) 3358; minus varibad_td3: +585 [+28, +1143]
- SIW (labelled, A1/A2's method) 3358; minus varibad_td3_b3: -437 [-772, -101]

VariBAD reproduction check: {'pass': True, 'means': {'rollout1': {'varibad_ppo': 1802.7, 'varibad_ppo_expert': 2058.4}, 'rollout2': {'varibad_ppo': 1807.5, 'varibad_ppo_expert': 2040.1}}, 'seeds': {'varibad_ppo': [0, 1, 2], 'varibad_ppo_expert': [0, 1, 2]}, 'rule': 'VariBAD rollout 2 >= 0.8 x expert rollout 2'}
