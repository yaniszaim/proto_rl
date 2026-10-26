# C1 (M4): SIW with the regime model learned from data

**Pre-registered success (plan C1):** -> **MET**.

| Check | Pass | Detail |
|---|---|---|
| supervised_keeps_90pct | ✓ | AO-E keeps 100.1% of SIW's gain over averaging, AO-U keeps 99.5% of SIW's gain over averaging |
| unsupervised_keeps_80pct | ✓ | AO-E keeps 100.6% of SIW's gain over averaging, AO-U keeps 100.2% of SIW's gain over averaging |
| em_recovers_4_of_5 | ✓ | AO-E 5/5, AO-U 5/5 |

## REC vs the true-model Bayes agent (mean over seeds [95% t-interval])

| Data | World | Tracker | REC | Detection delay | Missed switches | SIW, exact tracker (B1b) | Averaging (B1b) |
|---|---|---|---|---|---|---|---|
| main | AO-E | supervised | +2.5% [+1.0%, +4.0%] | 3.3 | 10.2% | +2.7% | +100.1% |
| main | AO-E | unsupervised | +2.1% [+1.8%, +2.4%] | 3.3 | 10.2% | +2.7% | +100.1% |
| main | AO-U | supervised | +3.5% [+2.0%, +5.0%] | 3.1 | 9.7% | +3.0% | +102.3% |
| main | AO-U | unsupervised | +2.9% [+1.3%, +4.4%] | 3.1 | 9.6% | +3.0% | +102.3% |

## Fitted models (regimes aligned to the true world for reporting)

| Data | World | Tracker | A | g | d | sigma | stay | true g, sigma |
|---|---|---|---|---|---|---|---|---|
| main | AO-E | supervised | 0.922 | (+0.342, -0.353) | (+0.006, +0.000) | 0.250 | (0.980, 0.982) | [0.35, -0.35], 0.25 |
| main | AO-E | unsupervised | 0.923 | (+0.341, -0.354) | (+0.005, +0.001) | 0.250 | (0.980, 0.982) | [0.35, -0.35], 0.25 |
| main | AO-U | supervised | 0.922 | (+0.342, -0.353) | (+0.006, +0.000) | 0.250 | (0.980, 0.982) | [0.35, -0.35], 0.25 |
| main | AO-U | unsupervised | 0.923 | (+0.341, -0.354) | (+0.005, +0.001) | 0.250 | (0.980, 0.982) | [0.35, -0.35], 0.25 |
