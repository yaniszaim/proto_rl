"""Stage-B machinery: rules inside the learner, stakes read from a critic, hidden-regime TD3 smoke run."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from protorl.actors.rules import siw_weights as siw_weights_np
from protorl.actors.torch_prototypes import TorchPrototypeActor
from protorl.actors.torch_rules import MITable, critic_stakes, decision_weights
from protorl.agents import TD3Config
from protorl.agents.td3_belief import train_td3_belief
from protorl.envs import SwitchingLQ
from protorl.eval import make_tape, rollout
from protorl.references import solve_regime_known


def test_critic_stakes_recover_quadratic_curvature():
    D = torch.tensor([0.2, 0.7])
    centre = torch.tensor([[-0.4, 0.9], [0.95, -0.2]])          # second centre near the action bound

    def q_fn(s, e, a):                                           # Q_i(s, a) = -D_i (a - centre_i(s))^2 + 3
        i = e.argmax(1)
        return -D[i] * (a - centre[torch.arange(len(s)), i]) ** 2 + 3.0

    k = critic_stakes(q_fn, torch.zeros(2, 1), centre, a_max=1.0, h=0.2)
    assert torch.allclose(k, D.expand(2, 2), atol=1e-5)


def test_torch_siw_matches_numpy_siw():
    env = SwitchingLQ(name="mirror", sigma=0.25)
    sol = solve_regime_known(env)
    rng = np.random.default_rng(0)
    x, b = rng.uniform(-2, 2, 300), rng.dirichlet([1.0, 1.0], 300)
    mu = sol.bank_actions(0, x)
    c_np = siw_weights_np(mu, b, sol.D[0], env, kappa=1.0)
    c_t = decision_weights("siw", torch.tensor(mu, dtype=torch.float32), torch.tensor(b, dtype=torch.float32),
                           torch.tensor(np.broadcast_to(sol.D[0], b.shape).copy(), dtype=torch.float32),
                           mi=MITable(env), kappa=1.0)[:, 0].numpy()
    a_np, a_t = c_np * mu[:, 0] + (1 - c_np) * mu[:, 1], c_t * mu[:, 0] + (1 - c_t) * mu[:, 1]
    assert np.quantile(np.abs(a_np - a_t), 0.95) < 1e-3


@pytest.mark.parametrize("rule", ["siw", "avg"])
def test_hidden_regime_td3_smoke(rule):
    env = SwitchingLQ(name="smoke", horizon=20)
    cfg = TD3Config(total_steps=800, warmup=200, batch=32, n_envs=4, eval_every=400, hidden=16)

    def make_actor(states, regimes):
        protos = np.stack([np.sort(states)[:: max(1, len(states) // 4)][:4]] * 2)
        return TorchPrototypeActor(protos, tau=0.25, mean=np.array([states.mean()]), std=np.array([states.std()]))

    agent, info = train_td3_belief(env, make_actor, cfg, seed=0, rule=rule, kappa=1.0, eval_fn=lambda a: 0.0,
                                   log=lambda m: None)
    assert info["updates"] > 0
    res = rollout(env, make_tape(env, 16, seed=1), agent.policy())
    assert np.isfinite(res.mean)
