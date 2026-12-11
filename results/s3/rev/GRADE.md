# S3, world rev (seeds 110-119)

**Pre-registered:** 1/2 checks hold.

| Check | Pass | Detail |
|---|---|---|
| S3-rev-1: averaging trapped (< 25% of the oracle) and SIW beats it | ✗ | averaging 5159, oracle 5811; SIW minus averaging +18 [-62, +98] |
| S3-rev-2: SIW reaches 80% of the oracle | ✓ | SIW 5177, oracle 5811 |

```
agent     avg     map  mlp_belief  oracle  rnn_td3  single_library     siw  varibad_td3
seed                                                                                   
110    5931.0  5666.0      6434.0  6110.0   2702.0          4802.0  5906.0       3040.0
111    2561.0  2429.0      6062.0  5669.0   3414.0          4800.0  2378.0       3285.0
112    5100.0  4794.0      6397.0  4881.0   1359.0          4890.0  5233.0       3712.0
113    4674.0  4696.0      5333.0  4762.0   1935.0          1516.0  4654.0       3038.0
114    4286.0  4137.0      5711.0  4603.0   2504.0          5075.0  4289.0       4157.0
115    5751.0  5685.0      5561.0  5963.0   4103.0          4953.0  5786.0       3213.0
116    5730.0  5786.0      4528.0  6541.0   1922.0          1615.0  5793.0       3606.0
117    5608.0  5607.0      6090.0  6820.0   4477.0          4201.0  5727.0       4554.0
118    5346.0  5558.0      7250.0  5941.0   3106.0          4975.0  5520.0       3849.0
119    6606.0  6698.0      5167.0  6819.0   1944.0          5249.0  6488.0       3702.0

agent
avg               5159.0
map               5106.0
mlp_belief        5853.0
oracle            5811.0
rnn_td3           2747.0
single_library    4208.0
siw               5177.0
varibad_td3       3616.0
```

- SIW minus map: +72 [-58, +202]
- SIW minus avg: +18 [-62, +98]
- SIW minus mlp_belief: -676 [-1733, +381]
- SIW minus single_library: +970 [-349, +2288]
- SIW minus rnn_td3: +2431 [+1270, +3591]
- SIW minus varibad_td3: +1562 [+705, +2419]
