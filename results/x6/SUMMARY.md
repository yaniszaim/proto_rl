# X6: ProtoHedge's own configuration (20 steps, 800 epochs, K = 100 / 500 cases)

| Pre-registered check | Pass | Detail |
|---|---|---|
| X6-0 BS: ProtoHedge within 1% of Deep Hedging in CVaR50 (paper -0.40%) | ✓ | +0.14% [+0.05%, +0.22%] |
| X6-0 SV: ProtoHedge within 1% of Deep Hedging in CVaR50 (paper -0.33%) | ✗ | -21.31% [-22.49%, -20.12%] |
| X6-1 SV: regime-aware beats ProtoHedge in CVaR5, lower bound > 0 | ✗ | -14.13% [-15.07%, -13.20%] |
| X6-2 SV: regime-aware non-inferior to ProtoHedge in CVaR50, lower bound > -1% | ✗ | -10.57% [-10.98%, -10.18%] |
| X6-3 BS: regime-aware non-inferior to ProtoHedge in CVaR5, lower bound > -1% | ✓ | -0.02% [-0.21%, +0.15%] |
| X6-4 SV, X5's library size (8 per regime vs 16): regime-aware beats ProtoHedge in CVaR5, lower bound > 0 | ✗ | -4.57% [-6.01%, -3.14%] |

**The replication gate failed in at least one world: X6-1 to X6-3 are reported but do not count as a test in the paper's regime (pre-registered).**

| World | Comparison | Metric | Change (+ = less risk) | 95% interval |
|---|---|---|---|---|
| BS | proto_single vs dh_none | CVaR50 | +0.14% | [+0.05%, +0.22%] |
| BS | proto_single vs dh_none | CVaR5 | -0.17% | [-0.51%, +0.16%] |
| BS | proto_single vs dh_none | CVaR1 | -0.03% | [-0.83%, +0.72%] |
| BS | regime_stakes vs proto_single | CVaR50 | +0.01% | [-0.04%, +0.05%] |
| BS | regime_stakes vs proto_single | CVaR5 | -0.02% | [-0.21%, +0.15%] |
| BS | regime_stakes vs proto_single | CVaR1 | -0.19% | [-0.63%, +0.25%] |
| BS | regime_stakes vs dh_none | CVaR50 | +0.15% | [+0.07%, +0.23%] |
| BS | regime_stakes vs dh_none | CVaR5 | -0.19% | [-0.50%, +0.10%] |
| BS | regime_stakes vs dh_none | CVaR1 | -0.22% | [-0.95%, +0.46%] |
| BS | regime_stakes vs regime_avg | CVaR50 | +0.00% | [+0.00%, +0.00%] |
| BS | regime_stakes vs regime_avg | CVaR5 | +0.00% | [+0.00%, +0.00%] |
| BS | regime_stakes vs regime_avg | CVaR1 | +0.00% | [+0.00%, +0.00%] |
| BS | regime_avg vs proto_single | CVaR50 | +0.01% | [-0.04%, +0.05%] |
| BS | regime_avg vs proto_single | CVaR5 | -0.02% | [-0.21%, +0.15%] |
| BS | regime_avg vs proto_single | CVaR1 | -0.19% | [-0.63%, +0.25%] |
| SV | proto_single vs dh_none | CVaR50 | -21.31% | [-22.49%, -20.12%] |
| SV | proto_single vs dh_none | CVaR5 | -40.54% | [-42.97%, -38.21%] |
| SV | proto_single vs dh_none | CVaR1 | -45.50% | [-49.53%, -41.55%] |
| SV | regime_stakes vs proto_single | CVaR50 | -10.57% | [-10.98%, -10.18%] |
| SV | regime_stakes vs proto_single | CVaR5 | -14.13% | [-15.07%, -13.20%] |
| SV | regime_stakes vs proto_single | CVaR1 | -16.25% | [-18.28%, -14.32%] |
| SV | regime_stakes vs dh_none | CVaR50 | -34.14% | [-35.42%, -32.85%] |
| SV | regime_stakes vs dh_none | CVaR5 | -60.40% | [-63.19%, -57.64%] |
| SV | regime_stakes vs dh_none | CVaR1 | -69.14% | [-74.03%, -64.04%] |
| SV | regime_stakes vs regime_avg | CVaR50 | -4.70% | [-5.13%, -4.28%] |
| SV | regime_stakes vs regime_avg | CVaR5 | -0.52% | [-1.22%, +0.18%] |
| SV | regime_stakes vs regime_avg | CVaR1 | -2.06% | [-3.49%, -0.69%] |
| SV | regime_avg vs proto_single | CVaR50 | -5.61% | [-6.14%, -5.05%] |
| SV | regime_avg vs proto_single | CVaR5 | -13.53% | [-14.51%, -12.55%] |
| SV | regime_avg vs proto_single | CVaR1 | -13.90% | [-15.68%, -12.18%] |
| SV | r3_stakes vs regime_stakes | CVaR50 | +5.47% | [+4.99%, +5.96%] |
| SV | r3_stakes vs regime_stakes | CVaR5 | +10.71% | [+10.00%, +11.39%] |
| SV | r3_stakes vs regime_stakes | CVaR1 | +11.49% | [+10.13%, +12.85%] |
| SV | r3_stakes vs proto_single | CVaR50 | -4.52% | [-5.17%, -3.84%] |
| SV | r3_stakes vs proto_single | CVaR5 | -1.90% | [-2.89%, -0.93%] |
| SV | r3_stakes vs proto_single | CVaR1 | -2.89% | [-4.59%, -1.31%] |
| SV | small_stakes vs small_single | CVaR50 | -0.10% | [-0.75%, +0.57%] |
| SV | small_stakes vs small_single | CVaR5 | -4.57% | [-6.01%, -3.14%] |
| SV | small_stakes vs small_single | CVaR1 | -4.43% | [-7.13%, -1.82%] |
| SV | proto_single vs small_single | CVaR50 | -4.04% | [-4.39%, -3.70%] |
| SV | proto_single vs small_single | CVaR5 | -9.42% | [-9.87%, -8.98%] |
| SV | proto_single vs small_single | CVaR1 | -8.21% | [-9.04%, -7.40%] |

| World | Agent | Mean | CVaR50 | CVaR5 | CVaR1 | Training (h) | runs |
|---|---|---|---|---|---|---|---|
| BS | dh_none | -0.0507 | -0.0583 | -0.0756 | -0.0880 | 0.5 | 5 |
| BS | proto_single | -0.0507 | -0.0583 | -0.0757 | -0.0880 | 1.0 | 5 |
| BS | regime_avg | -0.0507 | -0.0582 | -0.0757 | -0.0882 | 1.4 | 5 |
| BS | regime_stakes | -0.0507 | -0.0582 | -0.0757 | -0.0882 | 1.7 | 5 |
| SV | dh_none | -0.0586 | -0.0901 | -0.1636 | -0.2055 | 0.6 | 5 |
| SV | proto_single | -0.0618 | -0.1093 | -0.2299 | -0.2991 | 2.9 | 5 |
| SV | r3_stakes | -0.0614 | -0.1142 | -0.2343 | -0.3077 | 3.5 | 5 |
| SV | regime_avg | -0.0629 | -0.1154 | -0.2610 | -0.3406 | 3.6 | 5 |
| SV | regime_stakes | -0.0619 | -0.1208 | -0.2624 | -0.3477 | 3.9 | 5 |
| SV | small_single | -0.0614 | -0.1050 | -0.2101 | -0.2764 | 0.7 | 5 |
| SV | small_stakes | -0.0618 | -0.1051 | -0.2197 | -0.2886 | 1.3 | 5 |

HMM volatilities (annualised): {'BS': '[0.196, 0.198]', 'SV': '[0.169, 0.261]'}

Paper (Table 2, CVaR50 utility): ProtoHedge vs DH -0.40% (BS), -0.33% (SV); implied DH utility about -0.058 (BS) and -0.090 (SV); unhedged about -0.104 and -0.125.
