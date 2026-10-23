"""Learning the regime model from data (stage C)."""
import numpy as np

from protorl.envs import SwitchingLQ
from protorl.eval import make_tape
from protorl.filters.switching_regression import SwitchingRegression


def _collect(env, n_ep, seed):
    tape = make_tape(env, n_ep, seed=seed)
    rng = np.random.default_rng(seed + 1)
    x, X, A, Xn = tape.x0.copy(), [], [], []
    for t in range(env.horizon):
        a = rng.uniform(-1, 1, n_ep)
        xn, _ = env.step(x, a, tape.z[t], tape.eps[t])
        X.append(x); A.append(a); Xn.append(xn); x = xn
    return np.array(X).T, np.array(A).T, np.array(Xn).T, tape.z.T


def test_supervised_and_em_recover_the_model():
    env = SwitchingLQ(name="t", g=(0.35, -0.35), sigma=0.2, horizon=100)
    X, A, Xn, Z = _collect(env, 40, 3)
    sup = SwitchingRegression.fit_supervised(X, A, Xn, Z)
    assert np.allclose(sup.g, env.g_arr, atol=0.05) and abs(sup.sigma - env.sigma) < 0.02 and abs(sup.A - env.A) < 0.02
    em, recs = SwitchingRegression.fit_em(X, A, Xn, n_init=3, seed=0)
    em = em.align_to(env)
    assert np.allclose(em.g, env.g_arr, atol=0.05) and abs(em.sigma - env.sigma) < 0.02
    assert np.diag(em.T).min() > 0.9 and len(recs) == 3


def test_fitted_world_keeps_costs_and_changes_dynamics():
    env = SwitchingLQ(name="t", g=(0.35, -0.35), sigma=0.2, horizon=50)
    X, A, Xn, Z = _collect(env, 20, 4)
    fitted = SwitchingRegression.fit_supervised(X, A, Xn, Z).to_env(env)
    assert fitted.h == env.h and fitted.rho == env.rho and fitted.horizon == env.horizon
    assert np.allclose(fitted.g_arr, env.g_arr, atol=0.08) and fitted.T_arr.shape == (2, 2)
