"""Combination rules must reduce to each other where the theory says so; prototype actions must be
exact, traceable combinations of real reference cases."""
import numpy as np

from protorl.actors import (
    PrototypeLibrary, combine_average, combine_map, combine_siw, combine_stakes, extract_medoids,
    mutual_information,
)
from protorl.envs import SwitchingLQ

rng = np.random.default_rng(0)


def _random_inputs(n=200):
    mu = rng.uniform(-1, 1, (n, 2))
    p = rng.uniform(0, 1, n)
    b = np.stack([p, 1 - p], axis=1)
    k = np.array([0.17, 0.69])
    return mu, b, k


def test_one_hot_belief_selects_the_regime_library():
    mu, _, k = _random_inputs()
    b = np.tile([0.0, 1.0], (len(mu), 1))
    for a in (combine_average(mu, b), combine_stakes(mu, b, k), combine_map(mu, b)):
        np.testing.assert_allclose(a, mu[:, 1])


def test_equal_stakes_reduce_stakes_weighting_to_averaging():
    mu, b, _ = _random_inputs()
    np.testing.assert_allclose(combine_stakes(mu, b, np.array([0.3, 0.3])), combine_average(mu, b))


def test_siw_without_information_equals_stakes_weighting():
    env = SwitchingLQ("a", g=(0.35, -0.35))
    mu, b, k = _random_inputs()
    np.testing.assert_allclose(combine_siw(mu, b, k, env, lam=0.0), combine_stakes(mu, b, k), atol=1e-12)


def test_information_is_constant_in_the_action_under_exogenous_identification():
    env = SwitchingLQ("x", g=(0.35, 0.35), d=(0.1, -0.1), sigma=0.2)
    mu, b, k = _random_inputs(50)
    a = np.tile(np.linspace(-1, 1, 21), (50, 1))
    mi = mutual_information(env, a, b)
    assert np.max(mi.max(axis=1) - mi.min(axis=1)) < 1e-10
    # ... so SIW reduces to stakes weighting for any lambda
    np.testing.assert_allclose(combine_siw(mu, b, k, env, lam=5.0), combine_stakes(mu, b, k), atol=1e-12)


def test_mutual_information_matches_monte_carlo_and_vanishes_at_zero_action():
    env = SwitchingLQ("m", g=(0.35, -0.2), sigma=0.3)
    b = np.array([[0.3, 0.7]])
    for a0 in [0.0, 0.5, 1.0]:
        mi = mutual_information(env, np.array([[a0]]), b)[0, 0]
        z = rng.choice(2, size=400_000, p=b[0])
        y = env.g_arr[z] * a0 + env.sigma * rng.standard_normal(z.size)
        lp = -0.5 * ((y[:, None] - env.g_arr[None, :] * a0) / env.sigma) ** 2
        mix = np.log((b[0] * np.exp(lp)).sum(1))
        mc = np.mean(lp[np.arange(z.size), z] - mix)
        assert abs(mi - mc) < 3e-3
        if a0 == 0.0:
            assert mi < 1e-12


def test_siw_breaks_the_symmetric_tie_and_probes():
    # Mirror-image libraries at a 50/50 belief: averaging gives 0 (uninformative); SIW with a
    # positive information weight picks an informative action, toward regime 0 on an exact tie.
    env = SwitchingLQ("s", g=(0.35, -0.35), sigma=0.15)
    mu = np.array([[-0.8, 0.8]])
    b = np.array([[0.5, 0.5]])
    k = np.array([0.2, 0.2])
    assert abs(combine_average(mu, b)[0]) < 1e-12
    a = combine_siw(mu, b, k, env, lam=0.5)[0]
    assert a < -0.3


def test_prototype_decomposition_reconstructs_the_action_exactly():
    states = rng.normal(size=(2, 8))
    actions = rng.uniform(-1, 1, (2, 8))
    lib = PrototypeLibrary(states, actions, tau=0.3)
    s = rng.normal(size=100)
    w = lib.weights(s)
    np.testing.assert_allclose(w.sum(axis=-1), 1.0, atol=1e-12)
    c = rng.dirichlet([1, 1], size=100)
    contrib = lib.decompose(s, c)
    np.testing.assert_allclose(contrib.sum(axis=(1, 2)), lib.act(s, c), atol=1e-12)
    np.testing.assert_allclose(lib.act(s, c), (c * lib.recommendations(s)).sum(1), atol=1e-12)
    assert np.all(np.abs(lib.act(s, c)) <= 1.0 + 1e-12)


def test_medoids_are_distinct_real_states_and_exact_k():
    X = rng.normal(size=(500, 2))
    idx = extract_medoids(X, K=8, seed=0)
    assert len(idx) == 8 and len(set(idx.tolist())) == 8
    assert np.all((idx >= 0) & (idx < 500))
