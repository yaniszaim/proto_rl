"""The regime tracker must equal brute-force Bayes over all regime paths, and tapes must be reproducible."""
import itertools

import numpy as np

from protorl.envs import SwitchingLQ
from protorl.eval import make_tape, rollout
from protorl.filters import ExactFilter


def _brute_force_belief(env, xs, acts):
    """P(z_t = i | x_0..x_t, a_0..a_{t-1}) by enumerating every regime path z_0..z_t."""
    T, pi0 = env.T_arr, env.initial_belief()
    t = len(acts)
    post = np.zeros(env.R)
    for path in itertools.product(range(env.R), repeat=t + 1):
        w = pi0[path[0]]
        for s in range(t):
            w *= T[path[s], path[s + 1]]
            mu = env.A * xs[s] + env.g_arr[path[s]] * acts[s] + env.d_arr[path[s]]
            w *= np.exp(-0.5 * ((xs[s + 1] - mu) / env.sigma) ** 2)
        post[path[t]] += w
    return post / post.sum()


def test_filter_matches_brute_force():
    rng = np.random.default_rng(0)
    for env in [SwitchingLQ("a", g=(0.35, -0.2), sigma=0.3),
                SwitchingLQ("b", g=(0.35, 0.35), d=(0.1, -0.1), sigma=0.2, T=((0.9, 0.1), (0.3, 0.7)))]:
        filt = ExactFilter(env)
        x, b = np.array([0.3]), filt.initial(1)
        xs, acts = [0.3], []
        z = 0
        for _ in range(5):
            a = rng.uniform(-1, 1, 1)
            x_next = env.mean_next(x, a, np.array([z])) + env.sigma * rng.standard_normal(1)
            b = filt.update(b, x, a, x_next)
            xs.append(float(x_next[0])); acts.append(float(a[0]))
            x = x_next
            z = rng.choice(2, p=env.T_arr[z])
            np.testing.assert_allclose(b[0], _brute_force_belief(env, xs, acts), atol=1e-10)


def test_zero_action_gives_no_information_when_identification_is_action_dependent():
    env = SwitchingLQ("s", g=(0.35, -0.35))
    filt = ExactFilter(env)
    b = np.array([[0.5, 0.5]])
    b2 = filt.update(b, np.array([0.7]), np.array([0.0]), np.array([0.1]))
    np.testing.assert_allclose(b2, b, atol=1e-12)


def test_tapes_are_reproducible_and_regime_paths_follow_T():
    env = SwitchingLQ("t", T=((0.95, 0.05), (0.1, 0.9)))
    t1, t2 = make_tape(env, 3000, seed=7), make_tape(env, 3000, seed=7)
    np.testing.assert_array_equal(t1.z, t2.z)
    np.testing.assert_array_equal(t1.eps, t2.eps)
    z = t1.z
    stay0 = np.mean(z[1:][z[:-1] == 0] == 0)
    stay1 = np.mean(z[1:][z[:-1] == 1] == 1)
    assert abs(stay0 - 0.95) < 0.01 and abs(stay1 - 0.9) < 0.01


def test_non_oracle_policies_never_receive_the_regime():
    env = SwitchingLQ("n", horizon=20)
    tape = make_tape(env, 50, seed=1)
    seen = []

    def policy(t, x, b, *rest):
        seen.append(len(rest))
        return np.zeros(len(x))

    rollout(env, tape, policy, oracle=False)
    assert set(seen) == {0}
