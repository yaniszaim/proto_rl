"""Candidate combination rule: stakes-and-information routing (SIR), on frozen regime-optimal banks.

a(c) = c*mu_0(x) + (1-c)*mu_1(x),  c in [0, 1] (two regimes)
c*   = argmax_c  -sum_i b_i h_i (a(c) - mu_i(x))^2  +  lam * I(z ; x' | x, b, a(c))
where h_i = S_i g_i^2 + rho is the regime-i action curvature (stakes) and I is the mutual information between
the regime and the next state (computed by Gauss-Hermite quadrature). lam = 0 gives stakes weighting.
Every action stays an exact convex combination of the bank outputs.
"""
import sys

import numpy as np

sys.path.insert(0, ".")
import ambiguity_trap as m  # noqa: E402

E, W = np.polynomial.hermite_e.hermegauss(16)
W = W / W.sum()
CGRID = np.linspace(0.0, 1.0, 21)


def mutual_info(a, x, b, g, sigma):
    """I(z; x') for x' = A x + g_z a + sigma*eps; a, x: (N, C); b: (N, 2). Returns (N, C) in nats."""
    means = g[None, None, :] * a[..., None]  # innovation means (N, C, 2)
    tot = np.zeros(a.shape)
    for i in range(2):
        xi = means[..., i][..., None] + sigma * E  # samples of the innovation under regime i (N, C, Q)
        logp = -0.5 * ((xi[..., None] - means[:, :, None, :]) / sigma) ** 2  # (N, C, Q, 2)
        logmix = np.log(np.clip((b[:, None, None, :] * np.exp(logp)).sum(-1), 1e-300, None))
        tot += b[:, i][:, None] * ((logp[..., i] - logmix) * W).sum(-1)
    return tot


def sir_policy(lam):
    def pol(t, x, b, z, K, S, g, rng):
        mu = m.bank(t, x, K)  # (N, 2)
        h = S[t] * g ** 2 + m.RHO  # (2,)
        a = CGRID[None, :] * mu[:, :1] + (1 - CGRID[None, :]) * mu[:, 1:]  # (N, C)
        stakes = -(b[:, None, 0] * h[0] * (a - mu[:, :1]) ** 2 + b[:, None, 1] * h[1] * (a - mu[:, 1:]) ** 2)
        score = stakes + (lam * mutual_info(a, x[:, None].repeat(len(CGRID), 1), b, g, m.SIGMA_CUR) if lam > 0 else 0.0)
        # ties (symmetric problems) broken toward the more likely regime, then regime 0
        score = score + 1e-9 * (CGRID[None, :] - 0.5) * np.sign(b[:, :1] - b[:, 1:] + 1e-12)
        return a[np.arange(len(x)), np.argmax(score, 1)]
    return pol


if __name__ == "__main__":
    lams = [0.0, 0.02, 0.05, 0.1, 0.2, 0.5]
    for name in ["E1-S", "E1-A", "E1-M"]:
        g, sigma = m.CONFIGS[name]
        m.SIGMA_CUR = sigma
        print(f"\n=== {name}  (Bayes: E1-S 3.85, E1-A 18.3, E1-M 3.30; MAP: 4.02, 18.9, 3.35)")
        for lam in lams:
            c, se, sat, ent = m.simulate(sir_policy(lam), g, sigma, N=2000)
            tag = "stakes weighting" if lam == 0 else f"SIR lam={lam}"
            print(f"{tag:20s} cost {c:7.3f} +- {se:.3f} | mean belief entropy {ent:.3f}")
            sys.stdout.flush()
