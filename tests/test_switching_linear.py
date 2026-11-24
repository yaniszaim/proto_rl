"""The learned robot filter (filters/switching_linear.py): EM recovers the signal model of both robot benchmarks from
unlabelled sequences, and with the true parameters its filter is the benchmarks' exact filter."""
from __future__ import annotations

import numpy as np

from protorl.filters.switching_linear import SwitchingLinear, select_R


def simulate(W, d, sigma, stay, N, H, seed, speed=3.0):
    """Velocities that persist (an AR(1) per coordinate), Markov regimes, signals y = w_z . v + d_z + sigma eps."""
    rng = np.random.default_rng(seed)
    R, p = W.shape
    U = np.zeros((N, H, p))
    Z = np.zeros((N, H), int)
    Z[:, 0] = rng.integers(0, R, N)
    for t in range(1, H):
        U[:, t] = 0.98 * U[:, t - 1] + speed * np.sqrt(1 - 0.98 ** 2) * rng.normal(0, 1, (N, p))
        jump = rng.random(N) >= stay
        Z[:, t] = np.where(jump, (Z[:, t - 1] + 1 + rng.integers(0, max(R - 1, 1), N)) % R, Z[:, t - 1])
    Y = (U * W[Z]).sum(-1) + d[Z] + sigma * rng.normal(0, 1, (N, H))
    return U, Y, Z


def test_em_recovers_cheetah_model():
    W, d = np.array([[1.0], [-1.0]]), np.zeros(2)
    U, Y, Z = simulate(W, d, 1.0, 0.995, 30, 400, seed=0)
    Uv, Yv, _ = simulate(W, d, 1.0, 0.995, 10, 400, seed=1)
    m = SwitchingLinear.fit_em(U, Y, R=2, n_init=4, seed=0, U_val=Uv, Y_val=Yv)
    order = np.argsort(-m.W[:, 0])
    assert np.allclose(m.W[order, 0], [1.0, -1.0], atol=0.05)
    assert abs(m.sigma - 1.0) < 0.05
    assert np.all(np.diag(m.T) > 0.98)
    g = m.permuted(order).smooth(U, Y)
    assert (g.argmax(-1) == Z).mean() > 0.95                          # regimes recovered without labels


def test_em_recovers_ant_model():
    W, d = np.array([[1.0, 0], [-1.0, 0], [0, 1.0], [0, -1.0]]), np.zeros(4)
    U, Y, Z = simulate(W, d, 1.0, 0.995, 40, 400, seed=2)
    Uv, Yv, _ = simulate(W, d, 1.0, 0.995, 10, 400, seed=3)
    m = SwitchingLinear.fit_em(U, Y, R=4, n_init=6, seed=0, U_val=Uv, Y_val=Yv)
    ref = SwitchingLinear(W=W, d=d, sigma=1.0, T=np.eye(4), pi=np.full(4, 0.25))
    a = m.aligned_to(ref)
    assert np.abs(a.W - W).max() < 0.1
    assert abs(a.sigma - 1.0) < 0.05


def test_true_model_filter_equals_exact_filter():
    from protorl.benchmarks.cheetah_switch import CheetahSwitch, filter_update
    cfg = CheetahSwitch(sigma=2.0, stay=0.99)
    m = SwitchingLinear(W=np.array([[1.0], [-1.0]]), d=np.zeros(2), sigma=2.0, T=cfg.T_arr, pi=np.full(2, 0.5))
    rng = np.random.default_rng(0)
    b, v, y = rng.dirichlet([1, 1], 50), rng.normal(0, 3, 50), rng.normal(0, 3, 50)
    assert np.allclose(m.filter_step(b, v[:, None], y), filter_update(cfg, b, v, y))


def test_select_R_prefers_true_number():
    W, d = np.array([[1.0], [-1.0]]), np.zeros(2)
    U, Y, _ = simulate(W, d, 1.0, 0.995, 30, 300, seed=4)
    Uv, Yv, _ = simulate(W, d, 1.0, 0.995, 15, 300, seed=5)
    s = select_R(U, Y, Rs=(1, 2, 3), U_val=Uv, Y_val=Yv, n_init=3, seed=0)
    assert s[2]["val_loglik"] > s[1]["val_loglik"] + 50
    assert s[3]["val_loglik"] < s[2]["val_loglik"] + 5                  # a third regime buys almost nothing
