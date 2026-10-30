"""Combination rules: how regime recommendations mu_i(s) and the belief b become one action.

All rules except QMDP output a convex combination sum_i c_i mu_i(s) of the libraries'
recommendations, so the action stays an exact combination of reference cases.

    AVG       c_i = b_i                                  (the first proposal's rule)
    STK       c_i ∝ b_i k_i                              (probability x stakes)
    MAP       c = one-hot on the most likely regime (ties -> lowest index)
    TS        c = one-hot on a regime sampled from b
    QMDP      argmin_a sum_i b_i Q_i(s, a) for quadratic Q_i (reference rule, not a library blend)
    SIW       c = argmax_c [ -sum_i b_i k_i ||a(c) - mu_i||^2 + lambda * I(z; x' | s, b, a(c)) ]

SIW's information weight is either a constant `lam` (cost per nat) or the dimensionless form
lambda(s, b) = kappa * sum_i b_i k_i * max_ij (mu_i - mu_j)^2, which scales the bonus by the
stakes of choosing between libraries and vanishes when they agree.
"""
from __future__ import annotations

import numpy as np

_GH_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _gauss_hermite(n: int):
    if n not in _GH_CACHE:
        e, w = np.polynomial.hermite_e.hermegauss(n)
        _GH_CACHE[n] = (e, w / w.sum())
    return _GH_CACHE[n]


def combine_average(mu: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (b * mu).sum(axis=1)


def combine_stakes(mu: np.ndarray, b: np.ndarray, k: np.ndarray) -> np.ndarray:
    wts = b * np.broadcast_to(k, b.shape)
    return (wts * mu).sum(axis=1) / wts.sum(axis=1)


def combine_map(mu: np.ndarray, b: np.ndarray) -> np.ndarray:
    return mu[np.arange(len(mu)), np.argmax(b, axis=1)]


def combine_thompson(mu: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    u = rng.random(len(b))[:, None]
    idx = np.minimum((u > np.cumsum(b, axis=1)).sum(axis=1), b.shape[1] - 1)
    return mu[np.arange(len(mu)), idx]


def combine_qmdp(D: np.ndarray, B: np.ndarray, b: np.ndarray) -> np.ndarray:
    """argmin_a sum_i b_i (D_i a^2 + B_i a). D: (R,) or (N, R); B: (N, R)."""
    D = np.broadcast_to(D, b.shape)
    return -(b * B).sum(axis=1) / (2.0 * (b * D).sum(axis=1))


def mutual_information(env, a: np.ndarray, b: np.ndarray, nodes: int = 16) -> np.ndarray:
    """I(z; x' | b, a) in nats for a SwitchingLQ cell.

    The innovation x' - A x is a Gaussian mixture with component means g_i a + d_i and standard
    deviations sigma_i, mixed by the belief b. `a` has shape (N, C) (C candidate actions);
    `b` has shape (N, R). Returns (N, C). Computed by Gauss–Hermite quadrature.
    """
    e, w = _gauss_hermite(nodes)
    g, d, s = env.g_arr, env.d_arr, env.sigma_arr
    means = g[None, None, :] * a[..., None] + d[None, None, :]              # (N, C, R)
    logb = np.log(np.clip(b, 1e-300, None))[:, None, None, :]                # (N, 1, 1, R)
    out = np.zeros(a.shape)
    for i in range(env.R):
        y = means[..., i][..., None] + s[i] * e                             # (N, C, Q)
        # log densities up to a constant common to all components (log sigma_0 cancels in the MI)
        logp = -0.5 * ((y[..., None] - means[:, :, None, :]) / s) ** 2 - np.log(s / s[0])   # (N, C, Q, R)
        m = (logp + logb).max(axis=-1, keepdims=True)
        logmix = (m + np.log(np.exp(logp + logb - m).sum(axis=-1, keepdims=True)))[..., 0]
        out += b[:, i][:, None] * ((logp[..., i] - logmix) * w).sum(axis=-1)
    return np.maximum(out, 0.0)


def siw_weights(mu: np.ndarray, b: np.ndarray, k: np.ndarray, env, lam: float = 0.0,
                kappa: float | None = None, n_grid: int = 65, nodes: int = 16) -> np.ndarray:
    """SIW's decision weight c on regime 0, for two regimes (grid search over c in [0, 1]).

    The candidate set always contains the stakes-weighted weight, so lam = 0 (or an
    action-independent information term) returns STK exactly. Ties (symmetric problems) are
    broken toward the more likely regime, then toward regime 0. Returns shape (N,).
    """
    if mu.shape[1] != 2:
        raise NotImplementedError("SIW grid search is implemented for two regimes")
    N = len(mu)
    k = np.broadcast_to(k, b.shape)
    bk = b * k
    c_stk = bk[:, 0] / bk.sum(axis=1)
    grid = np.linspace(0.0, 1.0, n_grid)
    c = np.concatenate([np.tile(grid, (N, 1)), c_stk[:, None]], axis=1)       # (N, C)
    a = c * mu[:, :1] + (1.0 - c) * mu[:, 1:]
    score = -(bk[:, :1] * (a - mu[:, :1]) ** 2 + bk[:, 1:] * (a - mu[:, 1:]) ** 2)
    if kappa is not None:
        lam_eff = kappa * bk.sum(axis=1) * (mu[:, 0] - mu[:, 1]) ** 2
    else:
        lam_eff = np.full(N, float(lam))
    if np.any(lam_eff > 0):
        score = score + lam_eff[:, None] * mutual_information(env, a, b, nodes=nodes)
    side = np.where(b[:, 0] >= b[:, 1], 1.0, -1.0)[:, None]
    scale = 1e-12 * (1.0 + np.abs(score).max(axis=1, keepdims=True))
    score = score + scale * side * (c - 0.5)
    return c[np.arange(N), np.argmax(score, axis=1)]


def combine_siw(mu: np.ndarray, b: np.ndarray, k: np.ndarray, env, lam: float = 0.0,
                kappa: float | None = None, n_grid: int = 65, nodes: int = 16) -> np.ndarray:
    """Stakes-and-information weighting for two regimes: the action a = c mu_0 + (1 - c) mu_1."""
    c = siw_weights(mu, b, k, env, lam=lam, kappa=kappa, n_grid=n_grid, nodes=nodes)
    return c * mu[:, 0] + (1.0 - c) * mu[:, 1]


def combine_siw_multi(mu: np.ndarray, b: np.ndarray, k: np.ndarray, env, lam: float = 0.0,
                      kappa: float | None = None, n_grid: int = 65, nodes: int = 16) -> np.ndarray:
    """SIW for R >= 2 regimes with a scalar action (used when R > 2; two regimes keep combine_siw).

    Every blend sum_i c_i mu_i of the proposals is an action in [min_i mu_i, max_i mu_i], and the objective depends on
    the blend only through that action, so the search runs over the interval (plus the stakes point). The chosen action
    is an exact convex combination of the two proposals that bracket it. The information weight generalises the
    two-regime scale with the proposals' range: lam = kappa * sum_i b_i k_i * (max mu - min mu)^2.
    """
    N = len(mu)
    k = np.broadcast_to(k, b.shape)
    bk = b * k
    a_stk = (bk * mu).sum(axis=1) / bk.sum(axis=1)
    lo, hi = mu.min(axis=1), mu.max(axis=1)
    a = np.concatenate([lo[:, None] + (hi - lo)[:, None] * np.linspace(0.0, 1.0, n_grid)[None], a_stk[:, None]], axis=1)
    score = -(bk[:, None, :] * (a[:, :, None] - mu[:, None, :]) ** 2).sum(axis=-1)
    lam_eff = kappa * bk.sum(axis=1) * (hi - lo) ** 2 if kappa is not None else np.full(N, float(lam))
    if np.any(lam_eff > 0):
        score = score + lam_eff[:, None] * mutual_information(env, a, b, nodes=nodes)
    target = mu[np.arange(N), np.argmax(b, axis=1)]                   # ties: toward the most likely regime's proposal
    scale = 1e-12 * (1.0 + np.abs(score).max(axis=1, keepdims=True))
    score = score - scale * np.abs(a - target[:, None])
    return a[np.arange(N), np.argmax(score, axis=1)]


class FrozenLibraryPolicy:
    """A combination rule applied to *ideal* libraries: the regime-known optimal controllers.

    With ideal libraries and exact beliefs, any difference between rules is due to the rule
    alone (experiment I2). Stakes are the regime-known action curvatures D_i(t).
    """

    def __init__(self, sol, rule: str, lam: float = 0.0, kappa: float | None = None,
                 seed: int = 0, n_grid: int = 65):
        if rule not in RULES:
            raise ValueError(f"unknown rule {rule!r}; choose from {sorted(RULES)}")
        self.sol, self.rule, self.lam, self.kappa, self.n_grid = sol, rule, lam, kappa, n_grid
        self.rng = np.random.default_rng(seed)

    def __call__(self, t: int, x: np.ndarray, b: np.ndarray) -> np.ndarray:
        sol, rule = self.sol, self.rule
        if rule == "none":
            return np.zeros(len(x))
        if rule == "qmdp":
            return combine_qmdp(sol.D[t], sol.q_linear(t, x), b)
        mu = sol.bank_actions(t, x)
        if mu.shape[1] == 1:                       # a one-regime model: every rule is its single controller
            return mu[:, 0]
        if rule == "avg":
            return combine_average(mu, b)
        if rule == "stakes":
            return combine_stakes(mu, b, sol.D[t])
        if rule == "map":
            return combine_map(mu, b)
        if rule == "thompson":
            return combine_thompson(mu, b, self.rng)
        if rule == "siw":
            siw = combine_siw if mu.shape[1] == 2 else combine_siw_multi
            return siw(mu, b, sol.D[t], sol.env, lam=self.lam, kappa=self.kappa, n_grid=self.n_grid)
        raise AssertionError(rule)


RULES = {"none", "avg", "stakes", "qmdp", "map", "thompson", "siw"}


# ------------------------------------------------------------------ SIW for R regimes and vector actions (M1)
def mi_from_means(means: np.ndarray, b: np.ndarray, sigma: float, nodes: int = 16) -> np.ndarray:
    """I(z; y) in nats when y | z = i is N(means[..., i], sigma^2) and z ~ b. means (N, C, R), b (N, R) -> (N, C).
    Gauss-Hermite quadrature, as in mutual_information."""
    e, w = _gauss_hermite(nodes)
    logb = np.log(np.clip(b, 1e-300, None))[:, None, None, :]
    out = np.zeros(means.shape[:2])
    for i in range(means.shape[-1]):
        y = means[..., i][..., None] + sigma * e                                   # (N, C, Q)
        logp = -0.5 * ((y[..., None] - means[:, :, None, :]) / sigma) ** 2         # (N, C, Q, R)
        m = (logp + logb).max(axis=-1, keepdims=True)
        logmix = (m + np.log(np.exp(logp + logb - m).sum(axis=-1, keepdims=True)))[..., 0]
        out += b[:, i][:, None] * ((logp[..., i] - logmix) * w).sum(axis=-1)
    return np.maximum(out, 0.0)


def simplex_grid(R: int, n: int) -> np.ndarray:
    """Every weight vector on the simplex whose coordinates are multiples of 1/n. Shape (M, R)."""
    import itertools
    pts = [c for c in itertools.product(range(n + 1), repeat=R - 1) if sum(c) <= n]
    return np.array([list(c) + [n - sum(c)] for c in pts], dtype=float) / n


def siw_vector(mu: np.ndarray, b: np.ndarray, k, signal_means_fn, sigma: float, kappa: float, n_grid: int = 6,
               nodes: int = 16, from_weights: bool = False) -> np.ndarray:
    """SIW for R regimes and vector actions. Over a simplex grid of blends (plus the stakes blend),
        c* = argmax_c  -sum_i b_i k_i ||a(c) - mu_i||^2 + lambda I(z; y | b, a(c)),   a(c) = sum_j c_j mu_j,
    with lambda = kappa * sum_i b_i k_i * max_ij ||mu_i - mu_j||^2 (two regimes: X3's dimensionless weight) and I the
    information of the next signal, whose mean under regime i is signal_means_fn(a)[..., i].
    mu (N, R, A), b (N, R), k (R,) or (N, R); signal_means_fn: (N, C, A) -> (N, C, R). Returns actions (N, A).
    kappa = 0 gives the stakes blend. Ties go to the candidate nearest the most likely regime's recommendation.
    from_weights=True: signal_means_fn(c, a) also receives the blend weights c (N, C, R), for information over a horizon
    during which the blend is held (the outcome then depends on the weights, not only on the first action)."""
    N, R, _ = mu.shape
    bk = b * np.broadcast_to(np.asarray(k, dtype=float), b.shape)
    grid = simplex_grid(R, n_grid)
    cs = np.concatenate([np.broadcast_to(grid, (N,) + grid.shape), (bk / bk.sum(1, keepdims=True))[:, None]], axis=1)
    a = np.einsum("ncr,nra->nca", cs, mu)                                          # (N, C, A)
    score = -(bk[:, None, :] * ((a[:, :, None, :] - mu[:, None]) ** 2).sum(-1)).sum(-1)
    if kappa > 0:
        d2 = ((mu[:, :, None] - mu[:, None]) ** 2).sum(-1).max(axis=(1, 2))
        means = signal_means_fn(cs, a) if from_weights else signal_means_fn(a)
        score = score + (kappa * bk.sum(1) * d2)[:, None] * mi_from_means(means, b, sigma, nodes)
    best = mu[np.arange(N), np.argmax(b, axis=1)]
    score = score - 1e-12 * (1.0 + np.abs(score).max(axis=1, keepdims=True)) * ((a - best[:, None]) ** 2).sum(-1)
    return a[np.arange(N), np.argmax(score, axis=1)]
