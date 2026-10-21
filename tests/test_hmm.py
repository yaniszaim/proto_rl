"""The Gaussian HMM used to learn regimes from data (I5 on returns, C1 on simulated paths)."""
import numpy as np

from protorl.filters.hmm import GaussianHMM


def test_hmm_recovers_a_known_two_state_model():
    rng = np.random.default_rng(0)
    A = np.array([[0.98, 0.02], [0.05, 0.95]])
    mean, sd = np.array([0.0005, -0.001]), np.array([0.008, 0.025])
    z = [0]
    for _ in range(3999):
        z.append(rng.choice(2, p=A[z[-1]]))
    z = np.array(z)
    y = rng.normal(mean[z], sd[z])
    m = GaussianHMM.fit(y, n_init=3, seed=1)
    assert np.allclose(np.sqrt(m.var), sd, rtol=0.1)            # states sorted by variance
    assert np.allclose(np.diag(m.A), np.diag(A), atol=0.03)
    p = m.filter(y)
    assert np.allclose(p.sum(1), 1.0)
    assert ((p[:, 1] > 0.5) == (z == 1)).mean() > 0.9


def test_hmm_filter_is_causal():
    rng = np.random.default_rng(1)
    y = rng.normal(0, 0.01, 500)
    m = GaussianHMM.fit(y, n_init=2, seed=0, max_iter=50)
    full, head = m.filter(y), m.filter(y[:300])
    assert np.allclose(full[:300], head)                         # the past never sees the future
