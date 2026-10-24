# B3 (M3): faithful explanations

**Pre-registered success (plan B3):** -> **NOT MET**.

| Check | Pass | Detail |
|---|---|---|
| exact_reconstruction | ✓ | max error 2.4e-07 |
| siw_libraries_faithful | ✗ | AO-E +1.9%, AO-U +2.2%, XO-E +5.0%, XO-U +10.1% |
| averaging_distorts_libraries | ✓ | AO-E: averaging-trained minus SIW-trained fidelity +18.2%, AO-U: averaging-trained minus SIW-trained fidelity +26.3% |
| compact_explanations | ✓ | AO-E 2.08, AO-U 2.14, XO-E 2.54, XO-U 2.58 |

| World | Rule | REC vs Bayes | Library fidelity | Mean effective cases | Decisions with <= 3 cases | Max reconstruction error |
|---|---|---|---|---|---|---|
| AO-E | avg | +103.5% | +20.1% | 2.69 | 78% | 2.4e-07 |
| AO-E | siw | +1.7% | +1.9% | 2.08 | 100% | 8.2e-08 |
| AO-U | avg | +105.2% | +28.5% | 2.66 | 82% | 2.4e-07 |
| AO-U | siw | +2.0% | +2.2% | 2.14 | 99% | 1.3e-07 |
| XO-E | avg | +2.4% | +4.1% | 2.55 | 87% | 2.4e-07 |
| XO-E | siw | +2.8% | +5.0% | 2.54 | 87% | 2.4e-07 |
| XO-U | avg | +7.0% | +11.4% | 2.47 | 90% | 2.4e-07 |
| XO-U | siw | +6.7% | +10.1% | 2.58 | 88% | 2.4e-07 |
