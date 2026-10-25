# Audit of the empirical study's scoring: test (pooled table, ProtoHedge minus Deep Hedging)

The reported scoring reproduces the study's test outcomes to 4.3e-03. Pooled over ten underlyings with the study's own bootstrap (block 20, 2000 replicates, seed 20260828); positive = ProtoHedge better.

| Liability | Selection | Version | Mean difference | CVaR5 difference |
|---|---|---|---|---|
| european_call | best_screened_proto_mean | reported (paper) | +0.0024 [+0.0004, +0.0047] | +0.0191 [+0.0092, +0.0258] |
| european_call | best_screened_proto_mean | consistent, study's choice | +0.0041 [+0.0017, +0.0068] | +0.0025 [-0.0124, +0.0150] |
| european_call | best_screened_proto_mean | consistent, consistent choice | +0.0047 [+0.0027, +0.0068] | +0.0042 [-0.0088, +0.0151] |
| european_call | best_screened_proto_cvar05 | reported (paper) | -0.0009 [-0.0029, +0.0012] | +0.0292 [+0.0211, +0.0338] |
| european_call | best_screened_proto_cvar05 | consistent, study's choice | +0.0025 [+0.0003, +0.0049] | +0.0095 [-0.0020, +0.0191] |
| european_call | best_screened_proto_cvar05 | consistent, consistent choice | +0.0022 [-0.0000, +0.0045] | +0.0165 [+0.0072, +0.0240] |
| asian_call | best_screened_proto_mean | reported (paper) | +0.0037 [+0.0024, +0.0050] | -0.0032 [-0.0105, +0.0039] |
| asian_call | best_screened_proto_mean | consistent, study's choice | +0.0041 [+0.0026, +0.0057] | +0.0051 [-0.0045, +0.0125] |
| asian_call | best_screened_proto_mean | consistent, consistent choice | +0.0056 [+0.0040, +0.0072] | +0.0001 [-0.0091, +0.0074] |
| asian_call | best_screened_proto_cvar05 | reported (paper) | +0.0019 [+0.0005, +0.0031] | +0.0048 [-0.0010, +0.0099] |
| asian_call | best_screened_proto_cvar05 | consistent, study's choice | +0.0020 [+0.0003, +0.0037] | +0.0078 [-0.0012, +0.0141] |
| asian_call | best_screened_proto_cvar05 | consistent, consistent choice | +0.0027 [+0.0012, +0.0042] | +0.0065 [-0.0022, +0.0126] |
