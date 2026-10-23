# B2 (M2): matched baselines, regime hidden

Networks tuned on development worlds: mlp_belief: lr 0.0001, hidden 64 (worst development REC +3.8%); history: lr 0.001, hidden 128 (worst development REC +80.7%).

**Pre-registered success (plan B2):** SIW within 5 points of the best neural baseline in every world -> **MET**.

| Check | Pass | Detail |
|---|---|---|
| siw_within_5_of_best_neural | ✓ | AO-E -0.1%, AO-U -0.3%, XO-E -0.3%, XO-U +0.2%, AS-E +0.8%, AS-U -0.6%, XS-E -1.6%, XS-U +1.9% |
| siw_beats_single_library_AO-U | ✓ | single library minus SIW in AO-U: +25.1% (predicted >= +5 points) |
| report_single_library_minus_siw_AO-E |  | +12.8% |
| report_single_library_minus_siw_AO-U |  | +25.1% |
| report_single_library_minus_siw_XO-E |  | -0.8% |
| report_single_library_minus_siw_XO-U |  | -1.6% |
| report_single_library_minus_siw_AS-E |  | +0.7% |
| report_single_library_minus_siw_AS-U |  | +1.3% |
| report_single_library_minus_siw_XS-E |  | -0.2% |
| report_single_library_minus_siw_XS-U |  | -3.8% |

## REC vs Bayes, mean over seeds

| Agent | AO-E | AO-U | XO-E | XO-U | AS-E | AS-U | XS-E | XS-U | worst |
|---|---|---|---|---|---|---|---|---|---|
| SIW (B1b) | +1.9% | +2.7% | +2.8% | +5.7% | +2.3% | +1.8% | +3.1% | +9.1% | +9.1% |
| MAP (B1b) | +1.6% | +14.0% | +3.5% | +6.0% | +2.2% | +2.4% | +2.6% | +7.4% | +14.0% |
| averaging (B1b) | +105.6% | +100.5% | +2.7% | +6.6% | +1.7% | +2.0% | +3.4% | +6.4% | +105.6% |
| network given belief | +2.0% | +3.9% | +3.1% | +5.6% | +1.9% | +3.4% | +4.7% | +7.2% | +7.2% |
| network on history, no tracker | +56.9% | +58.7% | +12.8% | +20.6% | +13.2% | +25.9% | +17.9% | +60.9% | +60.9% |
| single library over (x, b), ProtoSAC-style | +14.7% | +27.9% | +1.9% | +4.2% | +3.0% | +3.1% | +2.8% | +5.3% | +27.9% |
| learned gate over the libraries | +2.0% | +3.0% | +10.0% | +14.2% | +1.5% | +2.4% | +9.8% | +8.3% | +14.2% |
