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


def _tiny_cfg():
    return TD3Config(total_steps=800, warmup=200, batch=32, n_envs=4, eval_every=400, hidden=16, refresh_steps=(500,),
                     refresh_window=200)


def test_baseline_actors_train_and_roll_out():
    from protorl.actors.torch_prototypes import GatedPrototypeActor, MLPActor, SingleLibraryActor
    env = SwitchingLQ(name="smoke", horizon=20)

    def mlp(states, obs):
        return MLPActor(1, obs.shape[1], hidden=16, mean=np.array([states.mean()]), std=np.array([states.std()]))

    def single(states, obs):
        xp = np.c_[states, obs[:, 0]]
        idx = np.linspace(0, len(xp) - 1, 6).astype(int)
        return SingleLibraryActor(xp[np.argsort(xp[:, 0])][idx], tau=0.25, mean=xp.mean(0), std=xp.std(0) + 1e-6)

    def gated(states, obs):
        protos = np.stack([np.sort(states)[:: max(1, len(states) // 4)][:4]] * 2)
        libs = TorchPrototypeActor(protos, tau=0.25, mean=np.array([states.mean()]), std=np.array([states.std()]))
        return GatedPrototypeActor(libs, 2, hidden=8, mean=np.array([states.mean()]), std=np.array([states.std()]))

    for make in (mlp, single, gated):
        agent, info = train_td3_belief(env, make, _tiny_cfg(), seed=0, rule="direct", log=lambda m: None)
        assert info["updates"] > 0
        assert np.isfinite(rollout(env, make_tape(env, 8, seed=1), agent.policy()).mean)


def test_history_agent_uses_no_tracker_and_keeps_its_own_history():
    from protorl.actors.torch_prototypes import MLPActor
    env = SwitchingLQ(name="smoke", horizon=20)

    def mlp(states, obs):
        assert obs.shape[1] == 2 * 7                     # W = 8: seven past states and seven past actions
        return MLPActor(1, obs.shape[1], hidden=16, mean=np.array([states.mean()]), std=np.array([states.std()]))

    agent, info = train_td3_belief(env, mlp, _tiny_cfg(), seed=0, rule="direct", history=8, log=lambda m: None)
    xs = [np.array([0.3, -0.2, 0.1]), np.array([0.5, 0.0, -0.4]), np.array([0.1, 0.1, 0.1])]
    p1, p2 = agent.policy(), agent.policy()              # fresh policies, same states, opposite beliefs
    for t, x in enumerate(xs):
        a1, a2 = p1(t, x, np.full((3, 2), 0.99)), p2(t, x, np.full((3, 2), 0.01))
        assert np.allclose(a1, a2)                       # the belief argument is never used
    p3 = agent.policy()                                  # same current state, different past: history matters
    p3(0, xs[0] + 1.0, None); p3(1, xs[1] - 1.0, None)
    assert a1.shape == (3,) and np.isfinite(p3(2, xs[2], None)).all()
    assert np.isfinite(rollout(env, make_tape(env, 8, seed=1), agent.policy()).mean)
