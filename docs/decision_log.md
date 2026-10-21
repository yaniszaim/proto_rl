# Decision log

Every choice that later results depend on is recorded here *before* the runs that test it. Never edit an entry after seeing the result it was meant to test; add a new dated entry instead.

## 2026-10-20 — I0/I1 conventions

1. **Observation convention.** In the benchmark cells, the regime is observed only through state transitions. Per-step costs are a training signal, not an observation, both for the agent's filter and for the Bayes reference. Reason: with unequal cost weights, an observed cost would reveal the regime exactly.
2. **Stakes.** A regime's stakes are its action curvature. In the frozen-library experiments these are the regime-known values D_i(t) = S_i(t) g_i² + ρ from the Riccati solution. The myopic version is k_i = h_i g_i² + ρ, and "equal" and "unequal (4×)" stakes are set with this myopic version.
3. **Factorial cells** (`configs/i1_cells.yaml`):
   - **Action-dependent:** g = (0.35, 0.20) for same direction, (0.35, −0.35) for opposite.
   - **Exogenous:** common gain 0.35, with d = (0.05, 0.15) for same direction and (0.10, −0.10) for opposite.
   - **Stakes:** set h₁ to reach k₁ = k₀ or 4k₀.
4. **Calibration targets.**
   - The Bayes-versus-oracle gap must lie in **[10%, 60%]** of the oracle cost. This was originally [10%, 40%]. It was widened *before* the frozen run, after a smoke test on tiny grids showed that the action-dependent, opposite-direction cells have an inherent gap of about 50%: a wrong guess pushes the state the wrong way. The purpose of the box is unchanged: uncertainty must matter, but the task must not be hopeless. No method comparison had been run.
   - The detection delay must lie in [3, 15] steps.
   - Calibration uses MAP over ideal libraries as a fast proxy for the Bayes agent. The final Bayes values are reported, and cells outside the targets are flagged "boundary" rather than forced.
5. **Seeds.**
   - Calibration tape: 10 000. Evaluation tape: 10 001 (shared by every method within a cell).
   - Development training seeds 0–9; confirmation seeds from 1 000 000, untouched until the confirmation stage.
6. **Grids.**
   - Bayes reference, base grid: nx = 201 on [−5, 5], 51 belief points, 41 actions, 12 quadrature nodes.
   - Accuracy check: nx = 301, 81 belief points, 61 actions, 16 nodes.
   - Regime-known validation DP: nx = 401, 201 actions, 16 nodes.

## 2026-10-20 — I1 outcome (frozen before any method comparison)

- **Noise levels** (`configs/i1_cells_frozen.yaml`): AS-E/U 0.10, AO-E/U 0.25, XS-E/U 0.10, XO-E 0.15, XO-U 0.125. The development worlds keep the proposal's values: E1-S 0.15, E1-A 0.30, E1-M 0.15.
- **Final Bayes-versus-oracle gaps** (the price of not knowing the regime): AO 38–48%, XO 12–14%, XS 7–8%, AS about 3%.
  - The XS cells were labelled "calibrated" from the MAP proxy, but their final Bayes gap is slightly below the 10% target: the proxy overstates the gap when the regime is revealed passively.
  - The AS cells cannot reach the target at any noise level; when the regimes agree on direction, the regime barely matters.
- **Roles:** AO and XO are the primary "regime matters" worlds; AS and XS are control worlds where the regime matters little. They are kept, not redesigned, as the plan prescribes.
- **Accuracy:**
  - The clipped-Riccati oracle matches the constrained DP within 0.1% (the largest gap is dev_E1-A, +0.06%, where actions saturate on about 20% of steps).
  - The refined Bayes grid changes costs by at most about 0.5% (grid value: AS-E 0.51%, every other cell ≤ 0.40%).
- **Official Bayes reference** for later experiments: the refined-grid solution (`bayes_fine_mean` in `results/i1/answer_key.csv`). The base grid is used only where speed matters, and it is at most about 0.5% worse.

## 2026-10-21 — I2 (A2) pre-registration, before running

- **Predictions and the grading rules** are in `configs/i2_predictions.yaml`, written before the run; they follow `experiment_plan.pdf` section A2. Success = at least 7 of 8 worlds pass all their clauses, and SIW has REC ≤ 10% in every world.
- **SIW's information weight is chosen on the development worlds only:**
  - constant λ from {0, 0.05, 0.1, 0.2, 0.5, 1, 2}, and dimensionless κ from {0.25, …, 16};
  - choose by the smallest worst-case REC across E1-S, E1-A, E1-M;
  - the primary form is whichever of the two has the smaller worst-case development REC (ties go to constant λ). Both forms are reported on the eight benchmark worlds.
- **The single library over (state, belief) (G-BEL)** is built in its ideal form: cases on a fixed (x, belief) grid of 6×3 = 18 or 12×5 = 60 points, with attached actions equal to the Bayes agent's action at t = 0. It tests whether a smooth case blend can represent the Bayes policy at all.
- **Reference:** the refined-grid Bayes agent, re-run on the shared evaluation tape (seed 10001, N = 4000), so differences can be paired episode by episode.
- **Robustness sweeps** on AO-E (information mechanism) and XO-U (stakes mechanism): persistence T_ii ∈ {0.9, 0.95, 0.98, 0.995}, noise ×{0.5, 1, 2}, and starting beliefs (0.7, 0.3) and (0.95, 0.05). These use the base-grid Bayes reference, which is at most about 0.5% from the refined one.
