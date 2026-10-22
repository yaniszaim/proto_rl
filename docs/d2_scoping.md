# D2 scoping: hedging under volatility regimes in the existing Deep Hedging / ProtoHedge code

Status (2026-10-22): implemented, not yet run. Code: `src/protorl/finance/` (bridge, world, regime agent),
`scripts/run_d2_vol_regimes.py`, tests in `tests/test_finance_d2.py`. D2's protocol will be fixed in the decision
log before its first full run, after timing one full-size training run.

## What already exists (`~/deephedging`, the code behind the empirical ProtoHedge paper)

- **World** (`world_torch.py`, `SimpleWorld_Spot_ATM`): simulated spot paths (Black–Scholes mode or
  stochastic vol/drift), an at-the-money call liability, trading costs, and a `data` dict with
  `market` (hedge returns, costs, payoff, bounds) and `features.per_step` (spot, time left, ...).
- **Gym** (`gym_torch.py`, `DeepHedgingGymTorch`): at each step it builds the agent's features from
  `features.per_step`, asks the agent for a trade, and accumulates P&L and costs along the path.
- **Objective** (`objectives_torch.py`): a risk measure (exponential utility or CVaR) of the liability
  offset `payoff + pnl - cost`.
- **Agents** (`agents_torch.py`): `VanillaHedgeAgent` (Deep Hedging network) and `ProtoHedgeAgent`
  (fixed prototype states in feature space, a learned projection, bounded learned prototype actions;
  the trade is a similarity-weighted sum of prototype actions).
- **Trainer** (`trainer_torch.py`): pathwise training, gradients flow through the simulated P&L.
  This is not TD-style RL, so no critic is involved.

`deephedging` is not an installed package. Its modules import `deephedging.*`, so D2 code needs the
parent of `~/deephedging` on the Python path (or a small packaging step). `cdxbasics` is installed.

## Why D2 needs no information term and no critic

Trades do not move prices, so what the agent learns about the regime does not depend on its trades.
By Proposition P4, SIW reduces exactly to stakes weighting. The stakes have a closed form: a hedge
error of size e held over one step costs about e² S² σ_i² Δt in P&L variance, so k_i ∝ σ_i². With
volatilities 15% and 35%, mistakes in the volatile regime cost about 5× more, so stakes weighting
should matter (Proposition P1).

## New pieces (in ProtoRL, importing the existing code)

1. **`RegimeVolWorld`**: Black–Scholes spot whose volatility switches between σ_L and σ_H by a
   Markov chain, with the same `data` layout as `SimpleWorld_Spot_ATM`. Extra per-step features: the
   belief b_t from a forward HMM filter on log returns (`protorl.filters.hmm.GaussianHMM` with the true
   parameters; fitted parameters later, as in C1), and the true regime (only for oracle baselines).
2. **`RegimeProtoHedgeAgent`**: one `ProtoHedgeAgent` library per regime on the market features, and
   decision weights from the belief: stakes weighting (c_i ∝ b_i σ_i²), averaging (c = b) or MAP. The
   trade is Σ_i c_i μ_i, so every trade still decomposes exactly into prototype contributions.
3. **Baselines, from the plan:** single-library ProtoHedge; averaging and MAP; Deep Hedging without
   the belief, with the belief, and with the true regime. All use the same CVaR objective, data,
   training budget and seeds.
4. **Evaluation:** held-out simulated paths (separate seed), CVaR5 and mean of the liability offset as
   in the empirical paper, paired comparisons on the same test paths, broken down by the regime at
   the episode start.

## Success (plan D2)

Lower tail risk than single-library ProtoHedge and than averaging, and close to Deep Hedging given the
belief.

## Effort

About 2–3 days of code (world, agent, script) plus compute. The training cost of a Deep Hedging run
on this CPU still needs measuring before the run plan is fixed.
