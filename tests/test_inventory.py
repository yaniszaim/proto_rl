"""The inventory family (stage D1): world, filter, exact references and combination rules."""
import numpy as np
from scipy.stats import norm

from protorl.actors.inventory_rules import InventoryLibraryPolicy
from protorl.envs.inventory import (InventorySwitching, inventory_filter_update, inventory_rollout,
                                    make_inventory_tape)
from protorl.references.inventory_dp import solve_inventory_bayes, solve_inventory_regime_known

ENV = InventorySwitching(name="t", horizon=12)


def test_filter_and_tape():
    b = np.full((2, 2), 0.5)
    b2 = inventory_filter_update(ENV.replace(T=((1.0, 0.0), (0.0, 1.0))), b, np.array([4.0, 13.0]))
    assert b2[0, 0] > 0.9 and b2[1, 1] > 0.9
    tape = make_inventory_tape(ENV, 5000, seed=0)
    assert tape.z.shape == (12, 5000) and abs(tape.z.mean() - 0.5) < 0.05
    assert SwitchingRoundTrip()


def SwitchingRoundTrip():
    return InventorySwitching.from_dict(ENV.to_dict()) == ENV


def test_regime_known_levels_are_newsvendor_quantiles_when_regimes_never_switch():
    env = ENV.replace(T=((1.0, 0.0), (0.0, 1.0)))
    sol = solve_inventory_regime_known(env)
    target = env.mu_arr + norm.ppf(env.p / (env.p + env.h)) * env.sd_arr
    assert np.allclose(sol.S[0], target, atol=0.26)                      # within about one grid step
    k = InventoryLibraryPolicy(sol, "stakes").stakes(0)                  # curvature (p + h) f_i(S_i)
    assert np.allclose(k, (env.p + env.h) * norm.pdf(norm.ppf(0.9)) / env.sd_arr, rtol=0.05)


def test_one_period_regret_rule_is_the_bayes_order_and_curvature_stakes_are_not():
    env = ENV.replace(horizon=1)
    sol, bay = solve_inventory_regime_known(env), solve_inventory_bayes(env)
    y, b1 = np.zeros(3), np.array([0.25, 0.5, 0.75])
    b = np.stack([1 - b1, b1], 1)
    bayes = bay.levels(0, y, b1)
    regret = InventoryLibraryPolicy(sol, "regret")(0, y, b)
    stakes = InventoryLibraryPolicy(sol, "stakes")(0, y, b)
    assert np.allclose(regret, bayes, atol=0.3)
    assert np.all(stakes < bayes - 1.0)                                  # curvature pulls toward the low-demand regime


def test_rules_combine_the_proposals_and_bayes_is_best():
    sol, bay = solve_inventory_regime_known(ENV), solve_inventory_bayes(ENV)
    rng = np.random.default_rng(0)
    y, b1 = rng.uniform(-5, 15, 50), rng.uniform(0, 1, 50)
    b = np.stack([1 - b1, b1], 1)
    mu = sol.levels(0, y)
    for rule in ("avg", "map", "stakes", "regret"):
        T = InventoryLibraryPolicy(sol, rule)(0, y, b)
        assert np.all(T >= mu.min(1) - 1e-9) and np.all(T <= mu.max(1) + 1e-9)
    tape = make_inventory_tape(ENV, 3000, seed=1)
    J = {r: inventory_rollout(ENV, tape, InventoryLibraryPolicy(sol, r)).mean() for r in ("avg", "regret")}
    J["bayes"] = inventory_rollout(ENV, tape, bay.policy()).mean()
    assert J["bayes"] <= min(J["avg"], J["regret"]) * 1.005
