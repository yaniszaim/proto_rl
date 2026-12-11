# S1 confirmation, ant: robots with no privileged information (seeds 110-119)

**Pre-registered:** 1/2 checks hold.

| Check | Pass | Detail |
|---|---|---|
| S1-1 hard: SIW beats the best learner | ✓ | best learner s2:single_library_sac (1054); SIW minus it +573 [+183, +962] |
| S1-2 hard: SIW beats MAP and averaging | ✗ | MAP +21 [-167, +209]; averaging +194 [-52, +441] |

Training filter used (development rule): v2
## easy

```
agent     avg  avg_labelled     map  map_labelled  map_stakes  map_stakes_labelled  map_stakes_privileged  mlp_belief  oracle  oracle_labelled  s2:mlp_belief_sac  s2:mlp_belief_td3  s2:rnn_td3  s2:single_library_sac  s2:single_library_td3  s2:varibad_ppo  s2:varibad_td3  single_library     siw  siw_labelled  siw_one_step  siw_privileged  stakes_blend  stakes_blend_labelled
seed                                                                                                                                                                                                                                                                                                                                                                                   
110    1633.0        2471.0  1763.0        2018.0      2085.0               2018.0                 1499.0      1088.0  2116.0           2372.0             3055.0             2511.0      1484.0                 3480.0                 1343.0          1222.0          3081.0          2653.0  2140.0        2332.0        2120.0          2069.0        2108.0                 2471.0
111    2118.0        2382.0  2100.0        1686.0      2074.0               1686.0                 2069.0      1438.0  2183.0           2124.0             2686.0             1877.0      1294.0                 2861.0                 1221.0          1088.0          1955.0          2585.0  2096.0        2542.0        2096.0          2115.0        2106.0                 2382.0
112    3005.0        2919.0  2974.0        2710.0      3032.0               2710.0                 3046.0       965.0  3102.0           2553.0             3089.0             2615.0      1655.0                 2047.0                 2661.0           989.0          2667.0          1502.0  3084.0        2837.0        3026.0          3060.0        2990.0                 2919.0
113    2745.0        2610.0  2709.0        2020.0      2746.0               2020.0                 2746.0      1464.0  2817.0           2688.0             1874.0              990.0      1797.0                 3856.0                 1218.0          1127.0          1917.0          1048.0  2747.0        2506.0        2739.0          2749.0        2739.0                 2610.0
114    3238.0        2783.0  3256.0        2698.0      3245.0               2698.0                 3180.0      1699.0  3345.0           2816.0             3059.0             2535.0       995.0                 3120.0                 1912.0          1470.0          3183.0          1192.0  3251.0        2776.0        3249.0          3275.0        3249.0                 2783.0
115    1925.0        2567.0  1831.0        2097.0      2227.0               2097.0                 1649.0       715.0  2427.0           2697.0             2927.0             2283.0      1052.0                 2554.0                 1578.0           993.0          4110.0          1875.0  2319.0        2489.0        2338.0          2332.0        2226.0                 2567.0
116    1766.0        2662.0  1722.0        2365.0      1732.0               2365.0                 1725.0       980.0  1822.0           2432.0             1128.0             1461.0      2739.0                 2771.0                  992.0          1061.0          3348.0          1888.0  1778.0        2720.0        1778.0          1775.0        1778.0                 2662.0
117    1691.0        2393.0  1592.0        1961.0      2079.0               1961.0                 1232.0       839.0  2216.0           2407.0             2085.0             2114.0      1384.0                 2804.0                 1731.0           990.0          3752.0          1188.0  2169.0        2401.0        2169.0          2140.0        2162.0                 2393.0
118    3183.0        2272.0  3179.0        1864.0      3200.0               1864.0                 3185.0      1126.0  3251.0           2176.0             2765.0             1389.0      1426.0                 3568.0                 1024.0           992.0          3107.0          1601.0  3140.0        2364.0        3181.0          3196.0        3164.0                 2272.0
119    2694.0        2312.0  2698.0        2014.0      2645.0               2014.0                 2711.0       978.0  2707.0           2212.0             2654.0             3134.0      2480.0                 2055.0                 2150.0          2630.0          1717.0          1010.0  2678.0        2393.0        2681.0          2714.0        2673.0                 2312.0

agent
avg                      2400.0
avg_labelled             2537.0
map                      2382.0
map_labelled             2143.0
map_stakes               2506.0
map_stakes_labelled      2143.0
map_stakes_privileged    2304.0
mlp_belief               1129.0
oracle                   2599.0
oracle_labelled          2448.0
s2:mlp_belief_sac        2532.0
s2:mlp_belief_td3        2091.0
s2:rnn_td3               1631.0
s2:single_library_sac    2912.0
s2:single_library_td3    1583.0
s2:varibad_ppo           1256.0
s2:varibad_td3           2884.0
single_library           1654.0
siw                      2540.0
siw_labelled             2536.0
siw_one_step             2538.0
siw_privileged           2543.0
stakes_blend             2520.0
stakes_blend_labelled    2537.0
```

- SIW minus mlp_belief: +1411 [+1066, +1757]
- SIW minus s2:mlp_belief_sac: +8 [-400, +416]
- SIW minus s2:mlp_belief_td3: +450 [-103, +1002]
- SIW minus s2:rnn_td3: +910 [+281, +1539]
- SIW minus s2:single_library_sac: -371 [-922, +179]
- SIW minus s2:single_library_td3: +957 [+568, +1347]
- SIW minus s2:varibad_ppo: +1284 [+817, +1751]
- SIW minus s2:varibad_td3: -343 [-1086, +399]
- SIW minus single_library: +886 [+187, +1585]
- SIW minus map: +158 [-7, +324]
- SIW minus avg: +141 [-20, +301]
- SIW minus siw_privileged: -2 [-28, +24]
- SIW minus siw_labelled: +4 [-352, +361]

## hard

```
agent     avg  avg_labelled     map  map_labelled  map_stakes  map_stakes_labelled  map_stakes_privileged  mlp_belief  oracle  oracle_labelled  s2:mlp_belief_sac  s2:mlp_belief_td3  s2:rnn_td3  s2:single_library_sac  s2:single_library_td3  s2:varibad_ppo  s2:varibad_td3  single_library     siw  siw_labelled  siw_one_step  siw_privileged  stakes_blend  stakes_blend_labelled
seed                                                                                                                                                                                                                                                                                                                                                                                   
110    1263.0         877.0  1308.0        1067.0      1178.0                809.0                 1428.0       985.0  2066.0           2288.0             1237.0              973.0       979.0                 1217.0                -1786.0           953.0           970.0           990.0  1309.0        1382.0        1140.0          1473.0        1145.0                 1105.0
111    1315.0        1160.0  1493.0         508.0      1513.0                561.0                 1481.0       980.0  2172.0           2020.0              974.0              991.0       955.0                 1062.0                 1018.0           976.0           787.0           931.0  1438.0        1686.0        1298.0          1491.0        1291.0                 1117.0
112    1851.0         942.0  2005.0        1319.0      1899.0               1271.0                 2175.0       967.0  3037.0           2431.0              926.0             1103.0       955.0                 1043.0                  613.0           927.0           965.0           959.0  2011.0        2022.0        1653.0          2302.0        1594.0                 1028.0
113     987.0         906.0   970.0        1006.0      -118.0                999.0                 1834.0       986.0  2737.0           2577.0              929.0              922.0       926.0                  967.0                  932.0           858.0           957.0           975.0   430.0        1731.0         430.0          1896.0         472.0                 1065.0
114    1780.0        1066.0  2233.0        1514.0      2286.0               1619.0                 2394.0       969.0  3288.0           2740.0             1067.0              969.0       978.0                 1137.0                  974.0           467.0           963.0           979.0  2461.0        2276.0        2096.0          2473.0        1897.0                 1235.0
115    1383.0        1023.0  1321.0        1044.0      1750.0               1031.0                 1558.0       987.0  2416.0           2621.0              963.0              970.0       969.0                  997.0                  640.0           970.0           961.0          1153.0  1838.0        1785.0        1774.0          1719.0        1742.0                 1264.0
116    1170.0        1248.0  1239.0        1131.0      1235.0               1321.0                 1253.0       991.0  1801.0           2352.0              896.0              923.0       975.0                  969.0                 1030.0           973.0           970.0           954.0  1301.0        1593.0        1202.0          1327.0        1194.0                 1321.0
117    1449.0         987.0  1425.0         758.0      1180.0                810.0                 1460.0       974.0  2210.0           2323.0              978.0              853.0       969.0                 1021.0                -2505.0           942.0           971.0           994.0  1476.0        1608.0        1476.0          1677.0        1498.0                  992.0
118    1561.0         836.0  2160.0         444.0      2194.0                614.0                 2155.0       981.0  3135.0           2042.0              973.0              974.0       963.0                 1019.0                  981.0           475.0           964.0           986.0  2089.0        1606.0        1658.0          2198.0        1564.0                  975.0
119    1564.0         971.0  1900.0         911.0      1905.0                923.0                 1890.0       549.0  2668.0           2130.0              951.0              821.0       963.0                 1110.0                  792.0           913.0           967.0           979.0  1915.0        1769.0        1708.0          1920.0        1663.0                 1481.0

agent
avg                      1432.0
avg_labelled             1002.0
map                      1605.0
map_labelled              970.0
map_stakes               1502.0
map_stakes_labelled       996.0
map_stakes_privileged    1763.0
mlp_belief                937.0
oracle                   2553.0
oracle_labelled          2352.0
s2:mlp_belief_sac         989.0
s2:mlp_belief_td3         950.0
s2:rnn_td3                963.0
s2:single_library_sac    1054.0
s2:single_library_td3     269.0
s2:varibad_ppo            845.0
s2:varibad_td3            947.0
single_library            990.0
siw                      1627.0
siw_labelled             1746.0
siw_one_step             1444.0
siw_privileged           1848.0
stakes_blend             1406.0
stakes_blend_labelled    1158.0
```

- SIW minus mlp_belief: +690 [+253, +1126]
- SIW minus s2:mlp_belief_sac: +637 [+233, +1042]
- SIW minus s2:mlp_belief_td3: +677 [+281, +1072]
- SIW minus s2:rnn_td3: +664 [+265, +1062]
- SIW minus s2:single_library_sac: +573 [+183, +962]
- SIW minus s2:single_library_td3: +1358 [+417, +2299]
- SIW minus s2:varibad_ppo: +781 [+285, +1277]
- SIW minus s2:varibad_td3: +679 [+278, +1081]
- SIW minus single_library: +637 [+236, +1037]
- SIW minus map: +21 [-167, +209]
- SIW minus avg: +194 [-52, +441]
- SIW minus siw_privileged: -221 [-545, +103]
- SIW minus siw_labelled: -119 [-457, +219]

