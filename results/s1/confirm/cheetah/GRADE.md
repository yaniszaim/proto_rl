# S1 confirmation, cheetah: robots with no privileged information (seeds 110-119)

**Pre-registered:** 1/2 checks hold.

| Check | Pass | Detail |
|---|---|---|
| S1-1 hard: SIW beats the best learner | ✗ | best learner s2:single_library_td3 (726); SIW minus it -6 [-377, +364] |
| S1-2 hard: SIW beats MAP and averaging | ✓ | MAP +270 [+55, +485]; averaging +715 [+378, +1052] |

Training filter used (development rule): v2
## easy

```
agent     avg  avg_labelled     map  map_labelled  map_stakes  map_stakes_labelled  map_stakes_privileged  oracle  oracle_labelled     siw  siw_blend  siw_labelled  siw_privileged  stakes_blend  stakes_blend_labelled
seed                                                                                                                                                                                                                    
110    2451.0        2814.0  2493.0        2476.0      2494.0               2476.0                 2493.0  2531.0           2571.0  2470.0     2435.0        3039.0          2469.0        2458.0                 2814.0
111    2554.0        3590.0  2560.0        3496.0      2582.0               3496.0                 2559.0  2582.0           3613.0  2620.0     2563.0        3741.0          2618.0        2594.0                 3590.0
112    2044.0        2968.0  2114.0        3007.0      2114.0               3007.0                 2117.0  2145.0           3305.0  2129.0     2092.0        3093.0          2130.0        2062.0                 2968.0
113    2378.0        2992.0  2384.0        2745.0      2455.0               2745.0                 2458.0  2465.0           2880.0  2429.0     2349.0        3119.0          2428.0        2408.0                 2992.0
114    1765.0        3318.0  1770.0        3347.0      1768.0               3347.0                 1767.0  1824.0           3055.0  1752.0     1763.0        3318.0          1776.0        1760.0                 3318.0
115    2212.0        3112.0  2228.0        3301.0      2225.0               3301.0                 2228.0  2274.0           3635.0  2230.0     2214.0        3259.0          2230.0        2206.0                 3112.0
116    2668.0        3190.0  2706.0        2980.0      2705.0               2980.0                 2700.0  2747.0           3314.0  2705.0     2709.0        3081.0          2703.0        2687.0                 3190.0
117     213.0        2813.0   203.0        3322.0       194.0               3322.0                  203.0   214.0           3451.0   200.0      218.0        3269.0           202.0         215.0                 2813.0
118    2774.0        4679.0  2810.0        4524.0      2810.0               4524.0                 2828.0  2817.0           4688.0  2844.0     2794.0        4458.0          2842.0        2776.0                 4679.0
119    1262.0        3757.0  1271.0        3521.0      1270.0               3521.0                 1255.0  1292.0           3516.0  1267.0     1274.0        3334.0          1264.0        1257.0                 3757.0

agent
avg                      2032.0
avg_labelled             3323.0
map                      2054.0
map_labelled             3272.0
map_stakes               2062.0
map_stakes_labelled      3272.0
map_stakes_privileged    2061.0
oracle                   2089.0
oracle_labelled          3403.0
siw                      2065.0
siw_blend                2041.0
siw_labelled             3371.0
siw_privileged           2066.0
stakes_blend             2042.0
stakes_blend_labelled    3323.0
```

## hard

```
agent    avg  avg_labelled    map  map_labelled  map_stakes  map_stakes_labelled  map_stakes_privileged  mlp_belief  oracle  oracle_labelled  rnn_td3  s2:mlp_belief_sac  s2:mlp_belief_td3  s2:rnn_td3  s2:rnn_td3_b3  s2:single_library_sac  s2:single_library_td3  s2:varibad_ppo  s2:varibad_td3  s2:varibad_td3_b3  single_library     siw  siw_blend  siw_labelled  siw_privileged  stakes_blend  stakes_blend_labelled  varibad
seed                                                                                                                                                                                                                                                                                                                                                                                                                                  
110     21.0        1118.0  727.0         641.0       920.0               1151.0                 1060.0       576.0  2118.0           1675.0    800.0              525.0              416.0       644.0          489.0                  672.0                  755.0          -502.0          -114.0               17.0           760.0   984.0      747.0        1438.0          1089.0         773.0                 1500.0   -111.0
111    182.0        1293.0  931.0        1068.0      1025.0               1608.0                 1146.0       610.0  2209.0           2480.0    536.0              754.0              732.0       632.0          351.0                 -211.0                  833.0          -568.0          -106.0              -50.0           831.0  1082.0      921.0        1661.0          1117.0         895.0                 1687.0   -104.0
112   -104.0         307.0  471.0         168.0       784.0                874.0                  904.0       658.0  1958.0           1637.0    332.0              884.0              597.0       401.0          685.0                  779.0                  550.0          -676.0          -275.0              -37.0           746.0   811.0      774.0        1396.0           930.0         779.0                 1417.0   -177.0
113    -81.0        1226.0  575.0         903.0       889.0               1448.0                  861.0         0.0  2093.0           2108.0    471.0              809.0              787.0       615.0          -79.0                  715.0                  678.0          -469.0           -98.0              -39.0           878.0   925.0      812.0        1768.0           913.0         813.0                 1818.0    -20.0
114    159.0        1267.0 -157.0        1233.0       718.0               1434.0                  745.0       554.0  1701.0           1935.0    316.0              502.0              614.0        22.0          563.0                 1062.0                  477.0          -540.0           -44.0              -32.0           652.0   698.0      701.0        1644.0           754.0         702.0                 1716.0    -46.0
115    323.0        1212.0  543.0        1065.0       307.0               1634.0                  719.0       636.0  1877.0           2354.0    873.0              427.0              324.0       600.0          571.0                  993.0                  810.0          -735.0           -54.0              -46.0           315.0   325.0      293.0        1937.0           736.0         304.0                 2025.0   -106.0
116   -124.0        1280.0  907.0        1074.0      1207.0               1394.0                 1364.0       655.0  2316.0           2370.0    598.0              764.0              712.0       748.0          608.0                  935.0                  652.0          -457.0          -197.0              -18.0           756.0  1197.0     1125.0        1484.0          1357.0        1053.0                 1732.0   -150.0
117   -148.0        1504.0 -141.0        1146.0      -165.0               1671.0                   48.0       789.0   205.0           2336.0    498.0              200.0              867.0       402.0         1048.0                  266.0                  891.0          -626.0          -130.0              352.0           744.0  -172.0     -218.0        2323.0            48.0        -192.0                 2308.0    -51.0
118   -119.0        1774.0  915.0        2109.0      1141.0               2449.0                 1230.0       619.0  2220.0           3341.0    528.0              333.0              657.0       619.0          340.0                  802.0                  715.0             NaN           -27.0              -49.0           464.0  1042.0      582.0        2190.0          1217.0         508.0                 2160.0    -83.0
119    -56.0         743.0 -274.0        1210.0       287.0               1334.0                  262.0       537.0  1030.0           2087.0    476.0              844.0              608.0       543.0          741.0                  749.0                  901.0          -484.0          -142.0              -81.0           728.0   308.0      567.0        1796.0           288.0         515.0                 1735.0    -83.0

agent
avg                         5.0
avg_labelled             1172.0
map                       450.0
map_labelled             1062.0
map_stakes                711.0
map_stakes_labelled      1500.0
map_stakes_privileged     834.0
mlp_belief                563.0
oracle                   1773.0
oracle_labelled          2232.0
rnn_td3                   543.0
s2:mlp_belief_sac         604.0
s2:mlp_belief_td3         632.0
s2:rnn_td3                523.0
s2:rnn_td3_b3             532.0
s2:single_library_sac     676.0
s2:single_library_td3     726.0
s2:varibad_ppo           -562.0
s2:varibad_td3           -119.0
s2:varibad_td3_b3           2.0
single_library            687.0
siw                       720.0
siw_blend                 631.0
siw_labelled             1764.0
siw_privileged            845.0
stakes_blend              615.0
stakes_blend_labelled    1810.0
varibad                   -93.0
```

- SIW minus mlp_belief: +157 [-227, +540]
- SIW minus rnn_td3: +177 [-160, +514]
- SIW minus s2:mlp_belief_sac: +116 [-163, +395]
- SIW minus s2:mlp_belief_td3: +88 [-248, +425]
- SIW minus s2:rnn_td3: +197 [-94, +489]
- SIW minus s2:rnn_td3_b3: +188 [-291, +668]
- SIW minus s2:single_library_sac: +44 [-361, +449]
- SIW minus s2:single_library_td3: -6 [-377, +364]
- SIW minus s2:varibad_ppo: +1246 [+932, +1560]
- SIW minus s2:varibad_td3: +839 [+519, +1158]
- SIW minus s2:varibad_td3_b3: +718 [+344, +1093]
- SIW minus single_library: +33 [-274, +340]
- SIW minus varibad: +813 [+489, +1138]
- SIW minus map: +270 [+55, +485]
- SIW minus avg: +715 [+378, +1052]
- SIW minus siw_privileged: -125 [-216, -33]
- SIW minus siw_labelled: -1044 [-1523, -565]

## lit

```
agent  avg_labelled  map_labelled  map_stakes_labelled  oracle_labelled  siw_labelled  stakes_blend_labelled
seed                                                                                                        
110          3105.0        2524.0               2524.0           2571.0        3281.0                 3105.0
111          3719.0        3512.0               3512.0           3613.0        3525.0                 3719.0
112          3227.0        3153.0               3153.0           3305.0        3277.0                 3227.0
113          2971.0        2846.0               2846.0           2880.0        2928.0                 2971.0
114          3029.0        3207.0               3207.0           3055.0        3204.0                 3029.0
115          3597.0        3573.0               3573.0           3635.0        3360.0                 3597.0
116          3107.0        2787.0               2787.0           3314.0        2718.0                 3107.0
117          3432.0        3318.0               3318.0           3451.0        3429.0                 3432.0
118          4519.0        4503.0               4503.0           4688.0        4649.0                 4519.0
119          3479.0        3552.0               3552.0           3516.0        3209.0                 3479.0

agent
avg_labelled             3419.0
map_labelled             3297.0
map_stakes_labelled      3297.0
oracle_labelled          3403.0
siw_labelled             3358.0
stakes_blend_labelled    3419.0
```

