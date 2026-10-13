"""Exact (grid) mode-observed optimum for E1 with action bounds, vs clipped Riccati. Evaluated by Monte Carlo."""
import numpy as np

A, RHO, GAMMA, H = 0.92, 0.05, 0.99, 200
T = np.array([[0.98, 0.02], [0.02, 0.98]])
CONFIGS = {"E1-S": (np.array([0.35, -0.35]), 0.15), "E1-A": (np.array([0.35, -0.20]), 0.30),
           "E1-M": (np.array([0.35, 0.15]), 0.15)}


def mode_dp(g, sigma, nx=401, xmax=4.0, na=201, ne=16):
    xs = np.linspace(-xmax, xmax, nx)
    acts = np.linspace(-1, 1, na)
    e, w = np.polynomial.hermite_e.hermegauss(ne)
    w = w / w.sum()
    V = np.zeros((H + 1, nx, 2))
    pol = np.zeros((H, nx, 2))
    for t in range(H - 1, -1, -1):
        Vbar = V[t + 1] @ T.T  # Vbar[:, i] = sum_j T_ij V_{t+1}(., j)
        for i in range(2):
            xn = A * xs[:, None, None] + g[i] * acts[None, :, None] + sigma * e[None, None, :]
            v = np.interp(xn, xs, Vbar[:, i])  # clamps outside the grid
            q = ((xn ** 2 + RHO * acts[None, :, None] ** 2 + GAMMA * v) * w).sum(-1)
            k = q.argmin(1)
            V[t, :, i] = q[np.arange(nx), k]
            pol[t, :, i] = acts[k]
    return xs, V, pol


def mc(policy, g, sigma, N=8000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, N)
    z = rng.integers(0, 2, N)
    cost = np.zeros(N)
    disc = 1.0
    for t in range(H):
        a = np.clip(policy(t, x, z), -1, 1)
        xn = A * x + g[z] * a + sigma * rng.standard_normal(N)
        cost += disc * (xn ** 2 + RHO * a ** 2)
        disc *= GAMMA
        z = np.where(rng.random(N) < T[z, z], z, 1 - z)
        x = xn
    return cost.mean(), cost.std() / np.sqrt(N)


for name, (g, sigma) in CONFIGS.items():
    P = np.zeros((H + 1, 2))
    K = np.zeros((H, 2))
    for t in range(H - 1, -1, -1):
        S = 1 + GAMMA * (T @ P[t + 1])
        K[t] = S * g * A / (S * g ** 2 + RHO)
        P[t] = S * A ** 2 * RHO / (S * g ** 2 + RHO)
    xs, V, pol = mode_dp(g, sigma)
    grid_cost = np.mean([0.5 * (np.interp(x0, xs, V[0, :, 0]) + np.interp(x0, xs, V[0, :, 1])) for x0 in np.linspace(-1, 1, 401)])
    m_r, s_r = mc(lambda t, x, z: -K[t, z] * x, g, sigma)
    m_d, s_d = mc(lambda t, x, z: np.where(z == 0, np.interp(x, xs, pol[t, :, 0]), np.interp(x, xs, pol[t, :, 1])), g, sigma)
    print(f"{name}: clipped Riccati {m_r:.3f} +- {s_r:.3f} | constrained mode-observed DP {m_d:.3f} +- {s_d:.3f} (grid value {grid_cost:.3f})")
