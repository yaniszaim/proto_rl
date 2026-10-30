# D1/D2: explanation quality on HalfCheetah (A5's models, seeds 110-119, 20 test episodes)

Per-decision metrics (mean and spread over seeds)

```
                return          decomposition_error      effective_cases        regime_coherence        return_without_top1           return_without_top3          
                  mean      std                mean  std            mean    std             mean    std                mean       std                mean       std
world agent                                                                                                                                                        
easy  single  2935.587  603.071                 0.0  0.0           2.725  0.541            0.991  0.010            1955.508   753.164            1466.782   470.151
      siw     3318.322  559.018                 0.0  0.0           2.013  0.182            0.930  0.030            1356.585   802.957             499.283   359.957
hard  single   852.428  234.587                 0.0  0.0           4.299  1.685            0.909  0.089             550.851   317.513             368.303   175.740
      siw     1954.755  251.225                 0.0  0.0           2.410  0.219            0.776  0.030            -775.892  1174.878           -1137.895  1183.797
```

Switches in the hard-world traces: 930. Figure: switch_traces.png.
