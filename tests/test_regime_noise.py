"""Per-regime noise levels (stage C2): nuisance regimes that differ only in sigma, and choosing the number of regimes."""
import numpy as np
from scipy.stats import norm

from protorl.actors import FrozenLibraryPolicy
from protorl.actors.rules import mutual_information
from protorl.envs import SwitchingLQ
from protorl.eval import make_tape
from protorl.filters.exact import ExactFilter
from protorl.filters.switching_regression import SwitchingRegression
from protorl.references import solve_belief_dp, solve_regime_known


def _collect(env, n_ep, seed, scale=1.0):
    tape = make_tape(env, n_ep, seed=seed)
    rng = np.random.default_rng(seed + 1)
    x, X, A, Xn = tape.x0.copy(), [], [], []
    for t in range(env.horizon):
        a = scale * rng.uniform(-1, 1, n_ep)
        xn, _ = env.step(x, a, tape.z[t], tape.eps[t])
        X.append(x); A.append(a); Xn.append(xn); x = xn
    return np.array(X).T, np.array(A).T, np.array(Xn).T, tape.z.T


NUIS = SwitchingLQ(name="nuisance", g=(0.35, 0.35), sigma=(0.1, 0.3), horizon=100)


def test_world_noise_and_likelihoods_follow_the_regime():
    assert np.allclose(NUIS.sigma_arr, [0.1, 0.3])
    assert np.allclose(SwitchingLQ(name="s", sigma=0.2).sigma_arr, [0.2, 0.2])
    rng = np.random.default_rng(0)
    x, a, eps = np.zeros(20000), np.zeros(20000), rng.normal(0, 1, 20000)
    for z, s in ((0, 0.1), (1, 0.3)):
        xn, _ = NUIS.step(x, a, np.full(20000, z), eps)
        assert abs(xn.std() - s) < 0.01
    xn = rng.normal(0, 0.2, 50)
    ll = NUIS.log_likelihoods(np.zeros(50), np.zeros(50), xn)
    assert np.allclose(ll, np.stack([norm.logpdf(xn, 0, 0.1), norm.logpdf(xn, 0, 0.3)], 1))
    assert SwitchingLQ.from_dict(NUIS.to_dict()) == NUIS


def test_filter_reads_the_noise_level_and_the_information_term_sees_it():
    f = ExactFilter(NUIS.replace(T=((1.0, 0.0), (0.0, 1.0))))
    b = np.full((2, 2), 0.5)
    small, large = np.full(2, 0.05), np.full(2, 0.6)
    b_small = f.update(b, np.zeros(2), np.zeros(2), small)
    b_large = f.update(b, np.zeros(2), np.zeros(2), large)
    assert b_small[0, 0] > 0.5 and b_large[0, 1] > 0.9
    mi = mutual_information(NUIS, np.zeros((1, 1)), np.array([[0.5, 0.5]]), nodes=40)[0, 0]
    rng = np.random.default_rng(1)                                    # Monte Carlo check of I(z; x')
    z = rng.integers(0, 2, 200000)
    y = rng.normal(0, 1, 200000) * NUIS.sigma_arr[z]
    p = np.stack([norm.pdf(y, 0, 0.1), norm.pdf(y, 0, 0.3)], 1)
    mc = np.mean(np.log(p[np.arange(len(z)), z] / p.mean(1)))
    assert mi > 0.05 and abs(mi - mc) < 0.01


def test_regimes_differing_only_in_noise_need_the_same_action():
    sol = solve_regime_known(NUIS)
    x = np.linspace(-2, 2, 9)
    bank = sol.bank_actions(0, x)
    assert np.allclose(bank[:, 0], bank[:, 1])
    assert sol.c[0, 1] > sol.c[0, 0]                                   # the noisier regime costs more
    dp = solve_belief_dp(NUIS.replace(horizon=6), nx=61, n_belief=11, na=21, ne=8)
    acts = dp.greedy_actions(0, np.array([-1.0, 0.0, 1.0]), np.array([0.2, 0.5, 0.8]))
    ref = solve_regime_known(NUIS.replace(horizon=6)).bank_actions(0, np.array([-1.0, 0.0, 1.0]))[:, 0]
    assert np.allclose(acts, ref, atol=0.1)                            # within the DP's action grid


def test_em_recovers_per_regime_noise_and_bic_counts_regimes():
    X, A, Xn, Z = _collect(NUIS, 40, 5)
    em, _ = SwitchingRegression.fit_em(X, A, Xn, n_init=3, seed=0, shared_sigma=False)
    assert np.allclose(np.sort(em.sigma), [0.1, 0.3], atol=0.02) and np.allclose(em.g, 0.35, atol=0.05)
    one, _ = SwitchingRegression.fit_em(X, A, Xn, R=1)
    n = X.size
    assert one.n_params() == 4 and em.n_params() == 1 + 4 + 2 + 2 + 1
    assert em.bic(n) < one.bic(n)                                     # fit sees the noise regimes
    single = SwitchingLQ(name="one", g=(0.35, 0.35), sigma=0.2, horizon=100)
    X1, A1, Xn1, _ = _collect(single, 40, 6)
    two, _ = SwitchingRegression.fit_em(X1, A1, Xn1, n_init=3, seed=0, shared_sigma=False)
    one1, _ = SwitchingRegression.fit_em(X1, A1, Xn1, R=1)
    assert one1.bic(X1.size) < two.bic(X1.size)                       # and no regimes where there are none


def test_one_regime_model_acts_through_its_single_controller():
    X, A, Xn, _ = _collect(NUIS, 20, 7)
    one, _ = SwitchingRegression.fit_em(X, A, Xn, R=1)
    world = one.to_env(NUIS)
    assert world.R == 1 and world.h == (1.0,) and world.T_arr.shape == (1, 1)
    pol = FrozenLibraryPolicy(solve_regime_known(world), "siw", kappa=10.0)
    x = np.linspace(-1, 1, 5)
    b = ExactFilter(world).initial(5)
    assert np.allclose(pol(0, x, b), solve_regime_known(world).bank_actions(0, x)[:, 0])
