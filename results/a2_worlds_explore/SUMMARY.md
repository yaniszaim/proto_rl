# Exploratory: Ant worlds (seed-0 libraries; 20 test episodes)

```
agent                    avg     map  map_stakes   none  oracle     siw  stakes
sigma stakes                                                                   
1.0   equal           2827.0  2283.0      2283.0  995.0  2846.0  3017.0  2974.0
      minus_x_costly  2738.0  2155.0      2516.0  992.0  2784.0  2966.0  2758.0
5.0   equal            952.0  1947.0      1947.0  995.0  2846.0  1037.0   966.0
      minus_x_costly   916.0  1665.0      1594.0  992.0  2784.0  1148.0  1155.0
10.0  equal            930.0   822.0       822.0  995.0  2846.0   936.0   936.0
      minus_x_costly   839.0   561.0      1028.0  992.0  2784.0  1003.0  1003.0
```

kappa chosen on development episodes:

```
sigma  stakes        
1.0    equal             2.0
       minus_x_costly    0.5
5.0    equal             4.0
       minus_x_costly    8.0
10.0   equal             0.5
       minus_x_costly    0.5
```
