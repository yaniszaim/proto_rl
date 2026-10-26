# C2: what counts as a regime -- choosing the number of regimes by fit (BIC) or by return

**Pre-registered success (plan C2):** choosing by return merges the nuisance regimes with equal or better return and a smaller library, and keeps decision-relevant regimes that choosing by fit merges -> **MET**.

| Check | Pass | Detail |
|---|---|---|
| nuisance_return_merges | ✓ | return picks 1 regime in 5/5 seeds (fit picks 1 in 0) |
| nuisance_return_no_worse | ✓ | test REC of the return choice minus the fit choice +0.00% (allowed up to +1%) |
| hard_premise_fit_merges | ✓ | fit picks 1 regime in 4/5 seeds (premise; else the hard world is uninformative) |
| hard_return_keeps | ✓ | return picks 2 regimes in 5/5 seeds |
| hard_return_better | ✓ | test REC of the fit choice minus the return choice +4120.77% (required at least +5%) |
| control_both_keep | ✓ | both criteria pick 2 regimes in 5/5 seeds |

Per world: how often each criterion picks each number of regimes, and the mean test REC (vs the true-model Bayes agent) of each choice and of each candidate.

| World | Decision-relevant regimes | Fit picks 1 / 2 | Return picks 1 / 2 | REC, fit choice | REC, return choice | REC, 1 regime | REC, 2 regimes |
|---|---|---|---|---|---|---|---|
| nuisance | 1 | 0 / 5 | 5 / 0 | -0.04% | -0.03% | -0.03% | -0.04% |
| hard | 2 | 4 / 1 | 0 / 5 | +4133.41% | +12.64% | +5190.96% | +12.64% |
| control | 2 | 0 / 5 | 0 / 5 | +1.67% | +1.67% | +4508.59% | +1.67% |
