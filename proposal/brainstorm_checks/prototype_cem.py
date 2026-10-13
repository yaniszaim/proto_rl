"""Best achievable prototype actors (reference actions optimized directly by CEM on the true objective,
exact filter, common random numbers), equal total K=18:
  B-soft : a = sum_i b_i sum_k w_ik(x) u_ik          (9 fixed x-prototypes per regime bank)
  B-MAP  : a = sum_k w_{i*k}(x) u_{i*k}, i*=argmax b  (same banks, hard routing)
  G-belief: a = sum_j w_j(x,p) u_j                    (6 x-locations x 3 belief locations {0, 1/2, 1})
"""
import sys

import numpy as np

A, RHO, GAMMA, H = 0.92, 0.05, 0.99, 200
T = np.array([[0.98, 0.02], [0.02, 0.98]])
CONFIGS = {"E1-S": (np.array([0.35, -0.35]), 0.15), "E1-A": (np.array([0.35, -0.20]), 0.30)}

PX_BANK = np.linspace(-2, 2, 9)
TAU_BANK = 0.125
PX_G = np.repeat(np.linspace(-2, 2, 6), 3)
PB_G = np.tile(np.array([0.0, 0.5, 1.0]), 6)
TAU_GX, TAU_GB = 0.32, 0.05


def softmax(z, axis=-1):
    z = z - z.max(axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis, keepdims=True)


def actions(kind, U, x, b):
    """U: (P, 18) bounded reference actions; x: (P, N); b: (P, N, 2). Returns (P, N)."""
    P, N = x.shape
    if kind in ("soft", "map"):
        w = softmax(-(x[..., None] - PX_BANK) ** 2 / TAU_BANK)  # (P, N, 9)
        mu = np.einsum("pnk,pik->pni", w, U.reshape(P, 2, 9))  # (P, N, 2)
        if kind == "soft":
            return (b * mu).sum(-1)
        i = np.argmax(b, -1)
        return np.take_along_axis(mu, i[..., None], -1)[..., 0]
    p = b[..., 0]
    w = softmax(-(x[..., None] - PX_G) ** 2 / TAU_GX - (p[..., None] - PB_G) ** 2 / TAU_GB)  # (P, N, 18)
    return np.einsum("pnk,pk->pn", w, U)


def rollout(kind, U, g, sigma, N, seed):
    P = U.shape[0]
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(-1, 1, N)
    z0 = rng.integers(0, 2, N)
    noise = rng.standard_normal((H, N))
    sw = rng.random((H, N))
    x = np.tile(x0, (P, 1))
    z = np.tile(z0, (P, 1))
    b = np.full((P, N, 2), 0.5)
    cost = np.zeros((P, N))
    disc = 1.0
    for t in range(H):
        a = actions(kind, U, x, b)
        xn = A * x + g[z] * a + sigma * noise[t]
        cost += disc * (xn ** 2 + RHO * a ** 2)
        disc *= GAMMA
        m = A * x[..., None] + g * a[..., None]
        ll = -0.5 * ((xn[..., None] - m) / sigma) ** 2
        ll -= ll.max(-1, keepdims=True)
        q = b * np.exp(ll)
        q /= q.sum(-1, keepdims=True)
        b = q @ T
        z = np.where(sw[t] < T[z, z], z, 1 - z)
        x = xn
    return cost


def init_mean(kind, g):
    P = np.zeros(2)
    for _ in range(400):
        S = 1 + GAMMA * (T @ P)
        K = S * g * A / (S * g ** 2 + RHO)
        P = S * A ** 2 * RHO / (S * g ** 2 + RHO)
    if kind in ("soft", "map"):
        u = np.concatenate([np.clip(-K[0] * PX_BANK, -1, 1), np.clip(-K[1] * PX_BANK, -1, 1)])
    else:  # belief p=b(0): p=1 -> regime 0 policy, p=0 -> regime 1 policy, p=1/2 -> MAP-like tie (regime 0)
        u = np.where(PB_G == 1.0, np.clip(-K[0] * PX_G, -1, 1),
                     np.where(PB_G == 0.0, np.clip(-K[1] * PX_G, -1, 1), np.clip(-K[0] * PX_G, -1, 1)))
    return np.arctanh(np.clip(u, -0.995, 0.995))


def cem(kind, g, sigma, gens=70, pop=48, elite=8, N=300, seed=7):
    rng = np.random.default_rng(seed)
    mean = init_mean(kind, g)
    std = np.full_like(mean, 1.0)
    best_raw, best_val = mean.copy(), np.inf
    for gen in range(gens):
        raw = mean + std * rng.standard_normal((pop, mean.size))
        raw[0] = mean
        vals = rollout(kind, np.tanh(raw), g, sigma, N, seed=1000 + gen % 5).mean(1)
        idx = np.argsort(vals)[:elite]
        mean = raw[idx].mean(0)
        std = 0.7 * std + 0.3 * (raw[idx].std(0) + 0.02)
        if vals[idx[0]] < best_val:
            best_val, best_raw = vals[idx[0]], raw[idx[0]].copy()
    return best_raw, mean


if __name__ == "__main__":
    for name in [a for a in sys.argv[1:]] or list(CONFIGS):
        g, sigma = CONFIGS[name]
        print(f"\n=== {name}  (Bayes belief-DP reference: E1-S 3.85, E1-A 18.3; oracle Z: E1-S 2.57, E1-A 12.0)")
        for kind in ("soft", "map", "gbelief"):
            r_init = rollout(kind, np.tanh(init_mean(kind, g))[None], g, sigma, 6000, 999)[0]
            best_raw, mean_raw = cem(kind, g, sigma)
            cands = np.tanh(np.stack([best_raw, mean_raw]))
            ev = rollout(kind, cands, g, sigma, 6000, 999)
            j = int(np.argmin(ev.mean(1)))
            print(f"{kind:8s} | init (regime-optimal refs): {r_init.mean():7.3f} +- {r_init.std()/np.sqrt(6000):.3f} | "
                  f"CEM-optimized refs: {ev[j].mean():7.3f} +- {ev[j].std()/np.sqrt(6000):.3f}")
            sys.stdout.flush()
