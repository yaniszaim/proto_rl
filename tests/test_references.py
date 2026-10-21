"""The answer keys must agree with each other where theory says they should."""
import numpy as np

from protorl.envs import SwitchingLQ
from protorl.references import (
    e0_bayes_action, e0_expected_cost, e0_regret, solve_belief_dp, solve_mode_dp, solve_regime_known,
)


def test_riccati_matches_dp_when_actions_are_unconstrained():
    # Wide action bounds: the closed-form affine Riccati solution is exactly optimal.
    env = SwitchingLQ("w", g=(0.35, -0.2), d=(0.1, -0.05), h=(1.0, 3.0), sigma=0.2, horizon=15, a_max=20.0)
    sol = solve_regime_known(env)
    dp = solve_mode_dp(env, nx=801, xmax=3.0, na=801, ne=20)
    for i in range(2):
        x = np.linspace(-1, 1, 11)
        np.testing.assert_allclose(sol.value(0, x, i), np.interp(x, dp.xs, dp.V[0, :, i]), rtol=2e-3, atol=2e-3)
        a_ric = sol.unclipped_bank(0, x)[:, i]
        a_dp = np.interp(x, dp.xs, dp.pol[0, :, i])
        np.testing.assert_allclose(a_ric, a_dp, atol=0.06)


def test_belief_dp_reduces_to_regime_known_dp_without_switching():
    # With T = identity a belief of exactly 1 never changes: the hidden-regime value at p = 1
    # must equal the regime-known value for regime 0.
    env = SwitchingLQ("i", g=(0.35, -0.35), sigma=0.2, horizon=10, T=((1.0, 0.0), (0.0, 1.0)))
    bdp = solve_belief_dp(env, nx=161, xmax=3.0, n_belief=11, na=41, ne=12, dtype=np.float64)
    mdp = solve_mode_dp(env, nx=161, xmax=3.0, na=41, ne=12)
    x = np.linspace(-1, 1, 9)
    v_belief = bdp._interp(bdp.V[0], x, np.ones_like(x))
    v_mode = np.interp(x, mdp.xs, mdp.V[0, :, 0])
    np.testing.assert_allclose(v_belief, v_mode, rtol=1e-6, atol=1e-6)


def test_e0_bayes_action_is_the_minimizer_and_averaging_is_optimal_only_with_equal_stakes():
    m = (-1.0, 1.0)
    for h in [(1.0, 1.0), (1.0, 9.0)]:
        for p in [0.1, 0.5, 0.8]:
            grid = np.linspace(-1, 1, 20001)
            a_num = grid[np.argmin(e0_expected_cost(p, grid, m, h))]
            assert abs(a_num - e0_bayes_action(p, m, h)) < 2e-4
            assert abs(e0_regret(p, e0_bayes_action(p, m, h), m, h)) < 1e-12
    p = 0.5
    avg = (1 - p) * m[0] + p * m[1]
    assert e0_regret(p, avg, m, (1.0, 1.0)) < 1e-12
    assert e0_regret(p, avg, m, (1.0, 9.0)) > 0.1
