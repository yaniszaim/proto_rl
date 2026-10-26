# B3 (M3): faithful explanations

**Pre-registered success (plan B3):** -> **MET**.

| Check | Pass | Detail |
|---|---|---|
| exact_reconstruction | ✓ | max error 2.4e-07 |
| siw_libraries_faithful | ✓ | AO-E +3.5%, AO-U +3.6%, XO-E +7.1%, XO-U +7.2% |
| averaging_distorts_libraries | ✓ | AO-E: averaging-trained minus SIW-trained fidelity +14.1%, AO-U: averaging-trained minus SIW-trained fidelity +28.8% |
| compact_explanations | ✓ | AO-E 2.07, AO-U 2.10, XO-E 2.61, XO-U 2.53 |

| World | Rule | REC vs Bayes | Library fidelity | Mean effective cases | Decisions with <= 3 cases | Max reconstruction error |
|---|---|---|---|---|---|---|
| AO-E | avg | +100.1% | +17.6% | 2.68 | 79% | 2.4e-07 |
| AO-E | siw | +2.8% | +3.5% | 2.07 | 100% | 8.2e-08 |
| AO-U | avg | +85.7% | +32.4% | 2.92 | 54% | 2.4e-07 |
| AO-U | siw | +2.1% | +3.6% | 2.10 | 99% | 1.6e-07 |
| XO-E | avg | +3.2% | +6.3% | 2.60 | 87% | 2.4e-07 |
| XO-E | siw | +3.6% | +7.1% | 2.61 | 86% | 2.4e-07 |
| XO-U | avg | +5.6% | +11.0% | 2.54 | 88% | 2.4e-07 |
| XO-U | siw | +4.7% | +7.2% | 2.53 | 89% | 2.1e-07 |
