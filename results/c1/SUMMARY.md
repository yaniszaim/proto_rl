# C1 (M4): SIW with the regime model learned from data

**Pre-registered success (plan C1):** -> **MET**.

| Check | Pass | Detail |
|---|---|---|
| supervised_keeps_90pct | ✓ | AO-E keeps 99.8% of SIW's gain over averaging, AO-U keeps 100.4% of SIW's gain over averaging |
| unsupervised_keeps_80pct | ✓ | AO-E keeps 99.9% of SIW's gain over averaging, AO-U keeps 99.7% of SIW's gain over averaging |
| em_recovers_4_of_5 | ✓ | AO-E 5/5, AO-U 5/5, XO-E 5/5, XO-U 5/5 |

## REC vs the true-model Bayes agent (mean over seeds [95% t-interval])

| Data | World | Tracker | REC | Detection delay | Missed switches | SIW, exact tracker (B1b) | Averaging (B1b) |
|---|---|---|---|---|---|---|---|
| main | AO-E | supervised | +2.1% [+1.4%, +2.8%] | 3.4 | 10.5% | +1.9% | +105.6% |
| main | AO-E | unsupervised | +2.0% [+1.4%, +2.7%] | 3.4 | 10.7% | +1.9% | +105.6% |
| main | AO-U | supervised | +2.3% [+1.5%, +3.2%] | 3.1 | 9.8% | +2.7% | +100.5% |
| main | AO-U | unsupervised | +3.0% [+1.6%, +4.5%] | 3.1 | 9.9% | +2.7% | +100.5% |
| main | XO-E | supervised | +19.5% [+18.5%, +20.5%] | 5.3 | 14.7% | +2.8% | +2.7% |
| main | XO-E | unsupervised | +19.7% [+18.2%, +21.3%] | 5.3 | 14.8% | +2.8% | +2.7% |
| main | XO-U | supervised | +18.3% [+10.1%, +26.6%] | 4.2 | 12.4% | +5.7% | +6.6% |
| main | XO-U | unsupervised | +18.2% [+16.0%, +20.3%] | 4.2 | 12.4% | +5.7% | +6.6% |
| small | AO-E | supervised | +1.6% [-0.3%, +3.6%] | 3.2 | 10.2% | +1.9% | +105.6% |
| small | AO-E | unsupervised | +1.7% [-4.1%, +7.4%] | 3.2 | 10.2% | +1.9% | +105.6% |
| small | AO-U | supervised | +3.2% [-11.8%, +18.1%] | 3.0 | 9.6% | +2.7% | +100.5% |
| small | AO-U | unsupervised | +2.3% [-1.8%, +6.3%] | 2.9 | 9.4% | +2.7% | +100.5% |

## Fitted models (regimes aligned to the true world for reporting)

| Data | World | Tracker | A | g | d | sigma | stay | true g, sigma |
|---|---|---|---|---|---|---|---|---|
| main | AO-E | supervised | 0.919 | (+0.353, -0.347) | (-0.003, -0.001) | 0.250 | (0.981, 0.981) | [0.35, -0.35], 0.25 |
| main | AO-E | unsupervised | 0.919 | (+0.352, -0.346) | (-0.003, -0.001) | 0.250 | (0.981, 0.981) | [0.35, -0.35], 0.25 |
| main | AO-U | supervised | 0.919 | (+0.353, -0.347) | (-0.003, -0.001) | 0.250 | (0.981, 0.981) | [0.35, -0.35], 0.25 |
| main | AO-U | unsupervised | 0.919 | (+0.352, -0.346) | (-0.003, -0.001) | 0.250 | (0.981, 0.981) | [0.35, -0.35], 0.25 |
| main | XO-E | supervised | 0.920 | (+0.352, +0.352) | (+0.098, -0.101) | 0.150 | (0.981, 0.981) | [0.35, 0.35], 0.15 |
| main | XO-E | unsupervised | 0.920 | (+0.351, +0.352) | (+0.099, -0.099) | 0.150 | (0.981, 0.981) | [0.35, 0.35], 0.15 |
| main | XO-U | supervised | 0.920 | (+0.352, +0.351) | (+0.098, -0.100) | 0.125 | (0.981, 0.981) | [0.35, 0.35], 0.125 |
| main | XO-U | unsupervised | 0.920 | (+0.351, +0.351) | (+0.099, -0.100) | 0.125 | (0.981, 0.980) | [0.35, 0.35], 0.125 |
| small | AO-E | supervised | 0.916 | (+0.353, -0.359) | (-0.004, -0.007) | 0.246 | (0.980, 0.980) | [0.35, -0.35], 0.25 |
| small | AO-E | unsupervised | 0.917 | (+0.355, -0.361) | (-0.001, -0.007) | 0.245 | (0.978, 0.977) | [0.35, -0.35], 0.25 |
| small | AO-U | supervised | 0.916 | (+0.353, -0.359) | (-0.004, -0.007) | 0.246 | (0.980, 0.980) | [0.35, -0.35], 0.25 |
| small | AO-U | unsupervised | 0.917 | (+0.355, -0.361) | (-0.001, -0.007) | 0.245 | (0.978, 0.977) | [0.35, -0.35], 0.25 |
