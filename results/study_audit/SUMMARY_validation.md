# Audit of the empirical study's scoring: validation

Every saved model scored as the study did (dt = 1/252; reproduces the recorded validation CVaR5 to 1.3e-05) and in its training world (dt = 0.02). Relative change = (consistent - reported) / |reported|; negative = more tail risk than reported.

| Liability | Family | Mean relative change of validation CVaR5 | Median | Share of fits worse than reported |
|---|---|---|---|---|
| asian_call | proto | +18.0% | +18.8% | 18% |
| asian_call | vanilla | +5.4% | +0.1% | 43% |
| european_call | proto | -7.5% | -5.3% | 63% |
| european_call | vanilla | -0.8% | -0.0% | 57% |

Validation-only selection rerun with the study's own function (bound-occupancy screen 0.5):

| Liability | Selection | Reported scoring reproduces the study's choice | Choice changes under consistent scoring |
|---|---|---|---|
| asian_call | best_screened_proto_cvar05 | 10/10 | 8/10 |
| asian_call | best_screened_proto_mean | 10/10 | 8/10 |
| european_call | best_screened_proto_cvar05 | 10/10 | 8/10 |
| european_call | best_screened_proto_mean | 10/10 | 8/10 |

Validation CVaR5 of the selected ProtoHedge minus Deep Hedging (mean over underlyings of seed-averaged differences; positive = ProtoHedge has less tail risk). Validation is where the selection happens, so this is optimistic for both scorings; test follows after D3.

| Liability | Selection | Reported scoring, study's choice | Consistent scoring, study's choice | Consistent scoring, consistent choice |
|---|---|---|---|---|
| asian_call | best_screened_proto_cvar05 | -0.0066 (5/10) | -0.0075 (5/10) | +0.0030 (5/10) |
| asian_call | best_screened_proto_mean | -0.0226 (4/10) | -0.0153 (4/10) | -0.0103 (5/10) |
| european_call | best_screened_proto_cvar05 | +0.0158 (6/10) | -0.0126 (5/10) | +0.0024 (5/10) |
| european_call | best_screened_proto_mean | -0.0070 (4/10) | -0.0264 (4/10) | -0.0193 (4/10) |
