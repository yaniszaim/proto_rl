"""Robustness of the E1-S result to the initial belief: the exact 'no control' equivalence of posterior averaging
holds only from the symmetric start b0 = (1/2, 1/2) with mirror-image banks; perturbed starts still cost ~2x Bayes."""
import sys

import numpy as np

sys.path.insert(0, ".")
import ambiguity_trap as m  # noqa: E402


def simulate_b0(policy, g, sigma, b0, N=4000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, N)
    z = rng.integers(0, 2, N)
    if b0 is None:
        u = rng.uniform(0, 1, N)
        b = np.stack([u, 1 - u], 1)
    else:
        b = np.tile(np.asarray(b0, float), (N, 1))
    K, S = m.riccati(g)
    cost = np.zeros(N)
    disc = 1.0
    ent = 0.0
    for t in range(m.H):
        a = np.clip(policy(t, x, b, z, K, S, g, rng), -1, 1)
        xn = m.A * x + g[z] * a + sigma * rng.standard_normal(N)
        cost += disc * (xn ** 2 + m.RHO * a ** 2)
        disc *= m.GAMMA
        mu = m.A * x[:, None] + g[None, :] * a[:, None]
        ll = -0.5 * ((xn[:, None] - mu) / sigma) ** 2
        ll -= ll.max(1, keepdims=True)
        q = b * np.exp(ll)
        q /= q.sum(1, keepdims=True)
        b = q @ m.T
        ent += np.mean(-(b * np.log(np.clip(b, 1e-300, None))).sum(1))
        z = np.where(rng.random(N) < m.T[z, z], z, 1 - z)
        x = xn
    return cost.mean(), cost.std() / np.sqrt(N), ent / m.H


if __name__ == "__main__":
    g, sigma = m.CONFIGS["E1-S"]
    for label in ["B-soft (posterior avg of banks)", "MAP routing", "QMDP (quadratic, exact argmin)"]:
        for b0 in [(0.5, 0.5), (0.55, 0.45), (0.7, 0.3), (0.95, 0.05), None]:
            c, se, ent = simulate_b0(m.POLICIES[label], g, sigma, b0)
            name = "U(0,1)" if b0 is None else str(b0)
            print(f"E1-S {label:32s} b0={name}: cost {c:7.3f} +- {se:.3f} | mean entropy {ent:.3f}")
    print("reference: Bayes 3.85, oracle 2.57, no control 13.83")
