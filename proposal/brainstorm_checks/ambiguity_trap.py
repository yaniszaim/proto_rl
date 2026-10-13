"""Numerical check of the 'ambiguity trap' and exact MJLS oracles for the E1 switching actuator.

x_{t+1} = A x_t + g_{z_t} a_t + sigma*eps,  cost x_{t+1}^2 + rho a_t^2,  a in [-1, 1],
T = [[.98,.02],[.02,.98]], H = 200, gamma = 0.99, x0 ~ U[-1,1], z0 uniform, b0 = (1/2, 1/2).
"""
import sys
import time

import numpy as np

A, RHO, GAMMA, H = 0.92, 0.05, 0.99, 200
T = np.array([[0.98, 0.02], [0.02, 0.98]])
CONFIGS = {
    "E1-S": (np.array([0.35, -0.35]), 0.15),
    "E1-A": (np.array([0.35, -0.20]), 0.30),
    "E1-M": (np.array([0.35, 0.15]), 0.15),
}


def riccati(g):
    """Mode-observed, unconstrained finite-horizon LQ (cost on x_{t+1}); returns gains K[t,i], curvatures."""
    P = np.zeros((H + 1, 2))
    K = np.zeros((H, 2))
    S_all = np.zeros((H, 2))
    for t in range(H - 1, -1, -1):
        S = 1.0 + GAMMA * (T @ P[t + 1])
        K[t] = S * g * A / (S * g ** 2 + RHO)
        P[t] = S * A ** 2 * RHO / (S * g ** 2 + RHO)
        S_all[t] = S
    return K, S_all


def simulate(policy, g, sigma, N=4000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, N)
    z = rng.integers(0, 2, N)
    b = np.full((N, 2), 0.5)
    K, S = riccati(g)
    cost = np.zeros(N)
    disc = 1.0
    sat = 0.0
    ent = 0.0
    for t in range(H):
        a = policy(t, x, b, z, K, S, g, rng)
        sat += np.mean(np.abs(a) > 1 + 1e-12)
        a = np.clip(a, -1, 1)
        xn = A * x + g[z] * a + sigma * rng.standard_normal(N)
        cost += disc * (xn ** 2 + RHO * a ** 2)
        disc *= GAMMA
        mu = A * x[:, None] + g[None, :] * a[:, None]
        ll = -0.5 * ((xn[:, None] - mu) / sigma) ** 2
        ll -= ll.max(1, keepdims=True)
        q = b * np.exp(ll)
        q /= q.sum(1, keepdims=True)
        b = q @ T
        ent += np.mean(-(b * np.log(np.clip(b, 1e-300, None))).sum(1))
        z = np.where(rng.random(N) < T[z, z], z, 1 - z)
        x = xn
    return cost.mean(), cost.std() / np.sqrt(N), sat / H, ent / H


def bank(t, x, K):
    """Regime-optimal bank outputs, bounded like prototype reference actions."""
    return np.clip(-K[t][None, :] * x[:, None], -1, 1)


POLICIES = {
    "oracle Z (Riccati, clipped)": lambda t, x, b, z, K, S, g, rng: -K[t, z] * x,
    "no control (a=0)": lambda t, x, b, z, K, S, g, rng: np.zeros_like(x),
    "B-soft (posterior avg of banks)": lambda t, x, b, z, K, S, g, rng: (b * bank(t, x, K)).sum(1),
    "stakes-weighted banks": lambda t, x, b, z, K, S, g, rng: (
        (b * (S[t] * g ** 2 + RHO)) * bank(t, x, K)).sum(1) / (b * (S[t] * g ** 2 + RHO)).sum(1),
    "QMDP (quadratic, exact argmin)": lambda t, x, b, z, K, S, g, rng: (
        -A * x * (b * S[t] * g).sum(1) / ((b * S[t] * g ** 2).sum(1) + RHO)),
    "MAP routing": lambda t, x, b, z, K, S, g, rng: bank(t, x, K)[np.arange(len(x)), np.argmax(b, 1)],
    "Thompson (sample regime from b)": lambda t, x, b, z, K, S, g, rng: bank(t, x, K)[
        np.arange(len(x)), (rng.random(len(x)) > b[:, 0]).astype(int)],
}
for ap in (0.2, 0.4):
    POLICIES[f"B-soft + probe {ap} when max b<0.9"] = (
        lambda ap: lambda t, x, b, z, K, S, g, rng: (b * bank(t, x, K)).sum(1)
        + np.where(b.max(1) < 0.9, ap * np.where(x >= 0, 1.0, -1.0) * np.sign(g[0] - g[1]) * -1.0, 0.0)
    )(ap)


def belief_dp(g, sigma, nx=121, xmax=3.0, npb=51, na=41, ne=12):
    """Finite-horizon DP over (x, p=b(0)) for the hidden-mode problem; returns value grids and greedy-action helper."""
    xs = np.linspace(-xmax, xmax, nx)
    ps = np.linspace(0, 1, npb)
    acts = np.linspace(-1, 1, na)
    e, w = np.polynomial.hermite_e.hermegauss(ne)
    w = w / w.sum()
    # Likelihood ratio depends only on (a, z, e): innovation = g_z a + sigma e.
    innov = g[None, :, None] * acts[:, None, None] + sigma * e[None, None, :]  # (na, 2, ne)
    l0 = np.exp(-0.5 * ((innov - g[0] * acts[:, None, None]) / sigma) ** 2)
    l1 = np.exp(-0.5 * ((innov - g[1] * acts[:, None, None]) / sigma) ** 2)
    P = ps[:, None, None, None]
    post = P * l0[None] / (P * l0[None] + (1 - P) * l1[None] + 1e-300)  # (np, na, 2, ne)
    pnext = post * T[0, 0] + (1 - post) * T[1, 0]
    xnext = A * xs[:, None, None, None] + innov[None]  # (nx, na, 2, ne)
    # Interpolation weights (clamped at the grid edge).
    fx = np.clip((xnext - xs[0]) / (xs[1] - xs[0]), 0, nx - 1 - 1e-9)
    ix = fx.astype(int)
    tx = fx - ix
    fp = np.clip(pnext * (npb - 1), 0, npb - 1 - 1e-9)
    ip = fp.astype(int)
    tp = fp - ip
    pz = np.stack([ps, 1 - ps], 1)  # (np, 2) prior prob of each mode
    stage = xnext ** 2 + RHO * acts[None, :, None, None] ** 2  # (nx, na, 2, ne)
    V = np.zeros((nx, npb))
    Vs = [None] * (H + 1)
    Vs[H] = V.copy()
    t0 = time.time()
    for t in range(H - 1, -1, -1):
        # V_{t+1}(x', p') with x' indexed (nx, na, 2, ne) and p' indexed (np, na, 2, ne)
        IX = ix[:, None]
        TX = tx[:, None]
        IP = ip[None]
        TP = tp[None]
        v = ((1 - TX) * (1 - TP) * V[IX, IP] + TX * (1 - TP) * V[IX + 1, IP]
             + (1 - TX) * TP * V[IX, IP + 1] + TX * TP * V[IX + 1, IP + 1])  # (nx, np, na, 2, ne)
        q = (stage[:, None] + GAMMA * v) @ w  # (nx, np, na, 2)
        q = (q * pz[None, :, None, :]).sum(-1)  # (nx, np, na)
        V = q.min(-1)
        Vs[t] = V
    return dict(xs=xs, ps=ps, acts=acts, e=e, w=w, Vs=Vs, secs=time.time() - t0, g=g, sigma=sigma)


def interp2(V, xs, ps, x, p):
    fx = np.clip((x - xs[0]) / (xs[1] - xs[0]), 0, len(xs) - 1 - 1e-9)
    ix = fx.astype(int)
    tx = fx - ix
    fp = np.clip(p * (len(ps) - 1), 0, len(ps) - 1 - 1e-9)
    ip = fp.astype(int)
    tp = fp - ip
    return ((1 - tx) * (1 - tp) * V[ix, ip] + tx * (1 - tp) * V[ix + 1, ip]
            + (1 - tx) * tp * V[ix, ip + 1] + tx * tp * V[ix + 1, ip + 1])


def dp_policy(dp):
    g, sigma, acts, e, w = dp["g"], dp["sigma"], dp["acts"], dp["e"], dp["w"]

    def pol(t, x, b, z, K, S, g_, rng):
        p = b[:, 0]
        best = np.full(len(x), np.inf)
        abest = np.zeros(len(x))
        Vn = dp["Vs"][t + 1]
        for a in acts:
            tot = np.zeros(len(x))
            for zz, pzz in ((0, p), (1, 1 - p)):
                for ek, wk in zip(e, w):
                    inn = g[zz] * a + sigma * ek
                    xn = A * x + inn
                    l0 = np.exp(-0.5 * ((inn - g[0] * a) / sigma) ** 2)
                    l1 = np.exp(-0.5 * ((inn - g[1] * a) / sigma) ** 2)
                    post = p * l0 / (p * l0 + (1 - p) * l1 + 1e-300)
                    pn = post * T[0, 0] + (1 - post) * T[1, 0]
                    tot += pzz * wk * (xn ** 2 + RHO * a ** 2 + GAMMA * interp2(Vn, dp["xs"], dp["ps"], xn, pn))
            better = tot < best
            best = np.where(better, tot, best)
            abest = np.where(better, a, abest)
        return abest

    return pol


if __name__ == "__main__":
    which = [a for a in sys.argv[1:] if not a.startswith("--")] or list(CONFIGS)
    for name in which:
        g, sigma = CONFIGS[name]
        print(f"\n=== {name}: g={g.tolist()}, sigma={sigma}")
        K, S = riccati(g)
        print(f"Riccati gains at t=0: K={K[0].round(3).tolist()}, curvature S g^2+rho={(S[0]*g**2+RHO).round(3).tolist()}")
        for label, pol in POLICIES.items():
            m, se, sat, ent = simulate(pol, g, sigma)
            print(f"{label:38s} cost {m:8.3f} +- {se:5.3f} | pre-clip saturation {sat:5.3f} | mean belief entropy {ent:5.3f}")
        if name == "E1-S" or "--dp" in sys.argv:
            dp = belief_dp(g, sigma, nx=161, xmax=4.0)
            ev0 = np.mean([interp2(dp["Vs"][0], dp["xs"], dp["ps"], np.array([x0]), np.array([0.5]))[0]
                           for x0 in np.linspace(-1, 1, 201)])
            print(f"belief DP solved in {dp['secs']:.1f}s; grid estimate of Bayes cost E[V0(x0, b=1/2)] = {ev0:.3f}")
            m, se, sat, ent = simulate(dp_policy(dp), g, sigma, N=2000, seed=1)
            print(f"{'Bayes-optimal (belief DP, greedy MC)':38s} cost {m:8.3f} +- {se:5.3f} | mean belief entropy {ent:5.3f}")
        sys.stdout.flush()
