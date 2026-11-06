# R3: real-data hedging on the corrected panel (SPY, QQQ, IWM, XLF)

**Pre-registered:** 0/3 checks hold (confirmation window 2022 to Aug 2025).

| Check | Pass | Detail |
|---|---|---|
| P1_fix_improves_proto | ✗ | -1.1% [-3.2%, +0.3%], 1/4 tickers |
| P2_proto_regime_noninferior_to_dh | ✗ | -17.0% [-45.4%, -6.6%], 1/4 tickers |
| P3_proto_regime_noninferior_to_mv | ✗ | +7.4% [-37.5%, +16.1%], 2/4 tickers |

Recipe selection on the analysis window (2019-2021), pooled CVaR5 (mean over tickers and seeds; higher = less risk):

| Family | study | dn | res | chosen |
|---|---|---|---|---|
| dh | -0.0101 | -0.0101 | -0.0088 | res |
| dh_belief | -0.0105 | -0.0107 | -0.0092 | res |
| proto | -0.0100 | -0.0099 | -0.0103 | dn |
| proto_belief | -0.0104 | -0.0103 | -0.0102 | res |
| proto_regime | -0.0107 | -0.0113 | -0.0117 | study |

Comparisons (relative change in seed-averaged CVaR5, mean over tickers; 95% paired moving-block bootstrap):

| Comparison | Window | Change | Interval | Tickers better |
|---|---|---|---|---|
| P1_proto_selected_vs_study | 2022_2025 | -1.1% | [-3.2%, +0.3%] | 1/4 |
| P1_proto_selected_vs_study | 2025 | -1.0% | [-10.3%, +0.9%] | 2/4 |
| P1_proto_selected_vs_study | analysis | +1.5% | [-1.2%, +4.1%] | 2/4 |
| P2_proto_regime_vs_dh | 2022_2025 | -17.0% | [-45.4%, -6.6%] | 1/4 |
| P2_proto_regime_vs_dh | 2025 | -5.2% | [-389.9%, +8.8%] | 3/4 |
| P2_proto_regime_vs_dh | analysis | -41.9% | [-76.1%, -22.2%] | 1/4 |
| P3_proto_regime_vs_mv | 2022_2025 | +7.4% | [-37.5%, +16.1%] | 2/4 |
| P3_proto_regime_vs_mv | 2025 | +11.3% | [-203.5%, +24.6%] | 3/4 |
| P3_proto_regime_vs_mv | analysis | +17.1% | [-10.4%, +31.9%] | 4/4 |
| x_proto_regime_vs_proto | 2022_2025 | -10.9% | [-18.9%, -2.9%] | 2/4 |
| x_proto_regime_vs_proto | 2025 | -18.0% | [-31.1%, +5.2%] | 1/4 |
| x_proto_regime_vs_proto | analysis | -13.6% | [-24.3%, -1.8%] | 1/4 |
| x_proto_regime_vs_delta | 2022_2025 | +22.5% | [-15.1%, +31.3%] | 4/4 |
| x_proto_regime_vs_delta | 2025 | +26.7% | [-62.6%, +37.8%] | 4/4 |
| x_proto_regime_vs_delta | analysis | +25.3% | [-8.7%, +40.0%] | 4/4 |
| x_proto_vs_mv | 2022_2025 | +15.9% | [-29.4%, +25.5%] | 4/4 |
| x_proto_vs_mv | 2025 | +24.6% | [-233.1%, +35.7%] | 4/4 |
| x_proto_vs_mv | analysis | +23.2% | [-6.0%, +40.1%] | 3/4 |
| x_dh_vs_mv | 2022_2025 | +17.3% | [-11.9%, +29.7%] | 3/4 |
| x_dh_vs_mv | 2025 | +12.6% | [-169.4%, +60.6%] | 3/4 |
| x_dh_vs_mv | analysis | +32.3% | [+9.1%, +43.5%] | 3/4 |
| x_dh_selected_vs_study | 2022_2025 | +9.3% | [-1.1%, +22.1%] | 4/4 |
| x_dh_selected_vs_study | 2025 | -3.0% | [-16.3%, +35.3%] | 2/4 |
| x_dh_selected_vs_study | analysis | +16.2% | [+8.0%, +26.8%] | 4/4 |
| x_proto_belief_vs_proto | 2022_2025 | +6.8% | [-5.6%, +23.4%] | 3/4 |
| x_proto_belief_vs_proto | 2025 | -1.1% | [-58.7%, +46.2%] | 2/4 |
| x_proto_belief_vs_proto | analysis | -1.7% | [-18.0%, +12.0%] | 1/4 |
| x_dh_belief_vs_dh | 2022_2025 | +4.4% | [-5.6%, +9.4%] | 3/4 |
| x_dh_belief_vs_dh | 2025 | +7.3% | [-54.7%, +18.7%] | 3/4 |
| x_dh_belief_vs_dh | analysis | -4.7% | [-15.5%, +0.7%] | 1/4 |
| x_mv_regime_vs_mv | 2022_2025 | -3.6% | [-7.8%, -1.6%] | 0/4 |
| x_mv_regime_vs_mv | 2025 | -3.3% | [-9.3%, +12.0%] | 0/4 |
| x_mv_regime_vs_mv | analysis | +1.1% | [-5.4%, +3.6%] | 3/4 |
| x_mv_vs_delta | 2022_2025 | +16.5% | [+7.2%, +21.6%] | 4/4 |
| x_mv_vs_delta | 2025 | +16.7% | [-1.5%, +33.3%] | 4/4 |
| x_mv_vs_delta | analysis | +10.3% | [-1.6%, +16.6%] | 3/4 |
| x_proto_regime_vs_proto_regime_study | 2022_2025 | +0.0% | [+0.0%, +0.0%] | 0/4 |
| x_proto_regime_vs_proto_regime_study | 2025 | +0.0% | [+0.0%, +0.0%] | 0/4 |
| x_proto_regime_vs_proto_regime_study | analysis | +0.0% | [+0.0%, +0.0%] | 0/4 |

Means over tickers and seeds:

```
                       analysis_mean  analysis_cvar05  calibration_mean  calibration_cvar05  test_mean  test_cvar05
family       recipe                                                                                                
delta        analytic         0.0023          -0.0149            0.0025             -0.0101    -0.0005      -0.0253
dh           dn               0.0053          -0.0101            0.0050             -0.0112     0.0022      -0.0178
             res              0.0049          -0.0088            0.0044             -0.0090     0.0030      -0.0178
             study            0.0051          -0.0101            0.0050             -0.0108     0.0023      -0.0177
dh_belief    dn               0.0059          -0.0107            0.0055             -0.0116     0.0027      -0.0184
             res              0.0045          -0.0092            0.0043             -0.0090     0.0027      -0.0163
             study            0.0064          -0.0105            0.0060             -0.0118     0.0032      -0.0180
mv           analytic         0.0025          -0.0132            0.0031             -0.0088     0.0000      -0.0212
mv_regime    analytic         0.0024          -0.0130            0.0030             -0.0092    -0.0003      -0.0220
proto        dn               0.0059          -0.0099            0.0057             -0.0104     0.0024      -0.0156
             res              0.0040          -0.0103            0.0043             -0.0087     0.0019      -0.0154
             study            0.0059          -0.0100            0.0057             -0.0103     0.0025      -0.0155
proto_belief dn               0.0059          -0.0103            0.0057             -0.0106     0.0024      -0.0160
             res              0.0037          -0.0102            0.0041             -0.0088     0.0017      -0.0156
             study            0.0058          -0.0104            0.0057             -0.0107     0.0025      -0.0157
proto_regime dn               0.0058          -0.0113            0.0059             -0.0111     0.0017      -0.0194
             res              0.0034          -0.0117            0.0041             -0.0086     0.0014      -0.0160
             study            0.0056          -0.0107            0.0057             -0.0112     0.0020      -0.0183
unhedged     analytic            NaN          -0.0534               NaN             -0.0453        NaN      -0.0543
```
