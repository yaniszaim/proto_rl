# A2 development: SIW with information over a horizon of H steps (Ant, seed-0 libraries, 20 test episodes)

```
agent         avg     map  map_stakes  oracle  siw_H1  siw_H10  siw_H20  siw_H5  siw_auto  stakes
world                                                                                            
s1_equal   2827.0  2283.0      2283.0  2846.0  3034.0   2950.0   2860.0  2536.0    3034.0  2974.0
s1_costly  2738.0  2155.0      2516.0  2784.0  2998.0   2619.0   2436.0  2753.0    2619.0  2758.0
s5_equal    952.0  1947.0      1947.0  2846.0   979.0   2447.0   2206.0  2207.0    2447.0   966.0
s5_costly   916.0  1665.0      1594.0  2784.0  1239.0   1990.0   1994.0  1854.0    1854.0  1155.0
```

Chosen kappa and development gap per H

```
    world    agent    H  kappa  dev_gap
 s1_equal   siw_H1  1.0    2.0   -0.312
 s1_equal   siw_H5  5.0    4.0   -0.214
 s1_equal  siw_H10 10.0    1.0   -0.229
 s1_equal  siw_H20 20.0    2.0   -0.304
 s1_equal siw_auto  1.0    2.0   -0.312
s1_costly   siw_H1  1.0    0.5   -0.261
s1_costly   siw_H5  5.0    0.5   -0.270
s1_costly  siw_H10 10.0    0.5   -0.282
s1_costly  siw_H20 20.0    0.5   -0.277
s1_costly siw_auto 10.0    0.5   -0.282
 s5_equal   siw_H1  1.0   16.0    0.538
 s5_equal   siw_H5  5.0    8.0    0.055
 s5_equal  siw_H10 10.0    1.0    0.044
 s5_equal  siw_H20 20.0    1.0    0.053
 s5_equal siw_auto 10.0    1.0    0.044
s5_costly   siw_H1  1.0   16.0    0.573
s5_costly   siw_H5  5.0    4.0    0.012
s5_costly  siw_H10 10.0    1.0    0.055
s5_costly  siw_H20 20.0    0.5    0.062
s5_costly siw_auto  5.0    4.0    0.012
```
