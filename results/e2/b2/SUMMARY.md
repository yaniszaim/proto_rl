# B2 (M2): matched baselines, regime hidden

Networks tuned on development worlds: mlp_belief: lr 0.0001, hidden 64 (worst development REC +3.8%); history: lr 0.001, hidden 128 (worst development REC +80.7%).

**Pre-registered success (plan B2):** SIW within 5 points of the best neural baseline in every world -> **MET**.

| Check | Pass | Detail |
|---|---|---|
| siw_within_5_of_best_neural | ✓ | AO-E +0.6%, AO-U +0.3%, XO-E +1.4%, XO-U +0.2%, AS-E +0.0%, AS-U -1.3%, XS-E +0.2%, XS-U +0.1% |
| siw_beats_single_library_AO-U | ✓ | single library minus SIW in AO-U: +25.0% (predicted >= +5 points) |
| report_single_library_minus_siw_AO-E |  | +13.4% |
| report_single_library_minus_siw_AO-U |  | +25.0% |
| report_single_library_minus_siw_XO-E |  | -0.8% |
| report_single_library_minus_siw_XO-U |  | -0.3% |
| report_single_library_minus_siw_AS-E |  | +1.7% |
| report_single_library_minus_siw_AS-U |  | +1.6% |
| report_single_library_minus_siw_XS-E |  | -1.5% |
| report_single_library_minus_siw_XS-U |  | -4.1% |

## REC vs Bayes, mean over seeds

| Agent | AO-E | AO-U | XO-E | XO-U | AS-E | AS-U | XS-E | XS-U | worst |
|---|---|---|---|---|---|---|---|---|---|
| SIW (B1b) | +2.7% | +3.0% | +3.4% | +4.8% | +1.6% | +1.7% | +3.6% | +10.2% | +10.2% |
| MAP (B1b) | +2.4% | +13.7% | +4.0% | +5.1% | +2.1% | +2.5% | +2.9% | +7.0% | +13.7% |
| averaging (B1b) | +100.1% | +102.3% | +3.3% | +5.2% | +1.5% | +2.2% | +3.6% | +9.2% | +102.3% |
| network given belief | +3.0% | +4.2% | +1.9% | +4.6% | +2.0% | +4.5% | +3.3% | +14.7% | +14.7% |
| network on history, no tracker | +69.1% | +69.1% | +13.8% | +24.7% | +11.0% | +23.2% | +14.4% | +91.3% | +91.3% |
| single library over (x, b), ProtoSAC-style | +16.1% | +28.1% | +2.5% | +4.5% | +3.3% | +3.3% | +2.1% | +6.1% | +28.1% |
| learned gate over the libraries | +2.0% | +2.7% | +11.4% | +15.1% | +1.6% | +3.0% | +7.9% | +10.0% | +15.1% |
