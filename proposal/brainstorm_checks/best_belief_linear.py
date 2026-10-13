"""Best policy in the belief-linear (B-soft) class a = sum_i b_i mu_i(x) with freely optimized banks mu_i,
versus MAP routing with freely optimized banks, under the exact filter. Common random numbers + Nelder-Mead.

Bank parametrization (time-invariant): mu_i(x) = clip(t0 + t1*x + t2*tanh(3x), -1, 1)  -> 3 params per bank.
"""
import sys

import numpy as np
from scipy.optimize import minimize

A, RHO, GAMMA, H = 0.92, 0.05, 0.99, 200
T = np.array([[0.98, 0.02], [0.02, 0.98]])
CONFIGS = {"E1-S": (np.array([0.35, -0.35]), 0.15), "E1-A": (np.array([0.35, -0.20]), 0.30)}


def banks(theta, x):
    th = theta.reshape(2, 3)
    return np.clip(th[:, 0][None] + th[:, 1][None] * x[:, None] + th[:, 2][None] * np.tanh(3 * x)[:, None], -1, 1)


def rollout(theta, g, sigma, rule, N, seed):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, N)
    z = rng.integers(0, 2, N)
    b = np.full((N, 2), 0.5)
    noise = rng.standard_normal((H, N))
    switch = rng.random((H, N))
    cost = np.zeros(N)
    disc = 1.0
    for t in range(H):
        mu = banks(theta, x)
        if rule == "soft":
            a = (b * mu).sum(1)
        else:
            a = mu[np.arange(N), np.argmax(b, 1)]
        xn = A * x + g[z] * a + sigma * noise[t]
        cost += disc * (xn ** 2 + RHO * a ** 2)
        disc *= GAMMA
        m = A * x[:, None] + g[None, :] * a[:, None]
        ll = -0.5 * ((xn[:, None] - m) / sigma) ** 2
        ll -= ll.max(1, keepdims=True)
        q = b * np.exp(ll)
        q /= q.sum(1, keepdims=True)
        b = q @ T
        z = np.where(switch[t] < T[z, z], z, 1 - z)
        x = xn
    return cost


def riccati_theta(g):
    P = np.zeros(2)
    for _ in range(400):  # stationary coupled Riccati
        S = 1 + GAMMA * (T @ P)
        K = S * g * A / (S * g ** 2 + RHO)
        P = S * A ** 2 * RHO / (S * g ** 2 + RHO)
    return np.array([0.0, -K[0], 0.0, 0.0, -K[1], 0.0])


for name in [a for a in sys.argv[1:]] or list(CONFIGS):
    g, sigma = CONFIGS[name]
    th0 = riccati_theta(g)
    starts = [th0,
              th0 + np.array([0.0, 0.5, 0.0, 0.0, 0.5, 0.0]),   # common proportional bias
              th0 + np.array([0.0, -0.5, 0.0, 0.0, -0.5, 0.0]),
              th0 + np.array([0.0, 0.0, 0.3, 0.0, 0.0, 0.3]),   # common saturating bias
              th0 + np.array([0.0, 0.0, -0.3, 0.0, 0.0, -0.3])]
    print(f"\n=== {name}")
    for rule in ("soft", "map"):
        f = lambda th: rollout(th, g, sigma, rule, 1500, 123).mean()
        best = None
        for s in starts:
            r = minimize(f, s, method="Nelder-Mead", options=dict(maxiter=900, xatol=1e-3, fatol=1e-3))
            if best is None or r.fun < best.fun:
                best = r
        c_ric = rollout(th0, g, sigma, rule, 8000, 999)
        c_opt = rollout(best.x, g, sigma, rule, 8000, 999)
        mu_half = banks(best.x, np.array([-0.5, -0.2, 0.2, 0.5])).mean(1)
        print(f"{rule:4s} | Riccati banks: {c_ric.mean():7.3f} +- {c_ric.std()/np.sqrt(8000):.3f} | "
              f"optimized banks: {c_opt.mean():7.3f} +- {c_opt.std()/np.sqrt(8000):.3f} | theta={np.round(best.x, 3).tolist()} | "
              f"action at b=1/2 for x=(-.5,-.2,.2,.5): {np.round(mu_half, 3).tolist()}")
        sys.stdout.flush()
