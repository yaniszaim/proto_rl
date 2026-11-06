# R4 calibration: inventory with censored demand on M5 sales (200 series; train 2011-13, validation 2014)

**Primary quantity** V_inv (validation cost reduction of SIW over the better adaptive forecaster, es_cens): **+24.8% [+18.7%, +30.8%]**, 147/200 series better -> **material** (rule: material if >= +5% and the interval excludes 0).

Chosen on the last training year: forecaster es_cens; information weight kappa = 0.25.

| Candidate | Baseline | Subset | Cost reduction | 95% interval | Series better |
|---|---|---|---|---|---|
| siw | es_cens | all | +24.8% | [+18.7%, +30.8%] | 147/200 |
| siw | es_cens | low volume | +19.3% | [+14.2%, +24.3%] | 57/67 |
| siw | es_cens | mid volume | +22.9% | [+13.2%, +32.1%] | 46/66 |
| siw | es_cens | high volume | +28.1% | [+17.8%, +37.4%] | 44/67 |
| siw | stakes | all | -0.3% | [-0.5%, -0.1%] | 63/200 |
| siw | stakes | low volume | -0.2% | [-0.5%, +0.0%] | 20/67 |
| siw | stakes | mid volume | -0.1% | [-0.4%, +0.1%] | 20/66 |
| siw | stakes | high volume | -0.5% | [-0.8%, -0.2%] | 23/67 |
| stakes | es_cens | all | +25.1% | [+19.0%, +31.0%] | 149/200 |
| stakes | es_cens | low volume | +19.5% | [+14.5%, +24.5%] | 58/67 |
| stakes | es_cens | mid volume | +23.0% | [+13.2%, +32.3%] | 47/66 |
| stakes | es_cens | high volume | +28.4% | [+18.3%, +37.6%] | 44/67 |
| stakes | avg | all | -2.1% | [-3.8%, -0.4%] | 79/200 |
| stakes | avg | low volume | -0.0% | [-1.5%, +1.4%] | 31/67 |
| stakes | avg | mid volume | -1.5% | [-3.5%, +0.3%] | 25/66 |
| stakes | avg | high volume | -3.5% | [-6.6%, -0.4%] | 23/67 |
| stakes | map | all | +5.0% | [+2.5%, +7.2%] | 131/200 |
| stakes | map | low volume | +5.6% | [+2.7%, +8.4%] | 42/67 |
| stakes | map | mid volume | +4.1% | [+1.5%, +6.5%] | 41/66 |
| stakes | map | high volume | +5.3% | [+0.7%, +9.3%] | 48/67 |
| siw | avg | all | -2.4% | [-4.3%, -0.7%] | 78/200 |
| siw | avg | low volume | -0.2% | [-1.8%, +1.4%] | 30/67 |
| siw | avg | mid volume | -1.6% | [-3.7%, +0.2%] | 26/66 |
| siw | avg | high volume | -3.9% | [-7.4%, -0.7%] | 22/67 |
| siw | map | all | +4.7% | [+2.1%, +6.9%] | 126/200 |
| siw | map | low volume | +5.4% | [+2.3%, +8.3%] | 41/67 |
| siw | map | mid volume | +3.9% | [+1.3%, +6.4%] | 40/66 |
| siw | map | high volume | +4.9% | [+0.0%, +9.0%] | 45/67 |
| es_cens | es | all | +2.2% | [+0.8%, +4.1%] | 14/200 |
| es_cens | es | low volume | +4.1% | [+0.1%, +10.7%] | 5/67 |
| es_cens | es | mid volume | +2.4% | [+0.0%, +5.0%] | 5/66 |
| es_cens | es | high volume | +1.3% | [+0.0%, +3.6%] | 4/67 |
| es_cens | blind | all | -7.7% | [-16.3%, +0.1%] | 85/200 |
| es_cens | blind | low volume | -13.3% | [-20.3%, -6.4%] | 18/67 |
| es_cens | blind | mid volume | -7.1% | [-21.7%, +5.1%] | 36/66 |
| es_cens | blind | high volume | -6.0% | [-20.2%, +8.2%] | 31/67 |
| full_info | siw | all | +1.0% | [+0.6%, +1.4%] | 131/200 |
| full_info | siw | low volume | +0.4% | [-0.0%, +0.9%] | 38/67 |
| full_info | siw | mid volume | +0.9% | [+0.3%, +1.7%] | 48/66 |
| full_info | siw | high volume | +1.2% | [+0.6%, +1.9%] | 45/67 |

| Policy | Validation cost | Stockout rate | Mean stock | Days with no stock (trap) |
|---|---|---|---|---|
| blind | 604,212 | 16.8% | 11.2 | 0.00% |
| es | 665,733 | 54.1% | 5.6 | 19.78% |
| es_cens | 650,985 | 52.6% | 5.6 | 16.87% |
| avg | 477,767 | 23.8% | 8.8 | 0.00% |
| map | 513,641 | 28.9% | 8.3 | 2.05% |
| stakes | 487,818 | 19.6% | 9.8 | 0.09% |
| siw | 489,393 | 19.1% | 9.9 | 0.01% |
| full_info | 484,631 | 20.0% | 9.7 | 0.17% |

Regime models: median lambda by state [0.75, 5.43, 12.0], median daily stay probability [0.59, 0.805, 0.66].
