"""The trainable PyTorch actors: exact equivalence with the NumPy library, bounds, TD3 smoke run."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from protorl.actors import PrototypeLibrary
from protorl.actors.torch_prototypes import MLPActor, TorchPrototypeActor
from protorl.agents import TD3Config, actor_policy, train_td3
from protorl.envs import SwitchingLQ
from protorl.eval import make_tape, rollout


def test_torch_prototype_actor_matches_numpy_library():
    rng = np.random.default_rng(0)
    states = rng.normal(0, 1, (2, 8))
    actor = TorchPrototypeActor(states, tau=0.3, a_max=1.0, mean=np.array([0.1]), std=np.array([0.7]),
                                init_actions=rng.uniform(-0.9, 0.9, (2, 8)))
    lib = actor.to_library()
    assert isinstance(lib, PrototypeLibrary)
    s = rng.normal(0, 1.5, 50)
    c = rng.dirichlet([1.0, 1.0], 50)
    with torch.no_grad():
        a_t = actor(torch.as_tensor(s[:, None], dtype=torch.float32), torch.as_tensor(c, dtype=torch.float32)).numpy()
        w_t = actor.weights(torch.as_tensor(s[:, None], dtype=torch.float32)).numpy()
    assert np.allclose(w_t, lib.weights(s), atol=1e-5)
    assert np.allclose(a_t, lib.act(s, c), atol=1e-5)
    assert np.allclose(lib.decompose(s, c).sum(axis=(1, 2)), lib.act(s, c), atol=1e-12)
    assert np.all(np.abs(lib.actions) <= 1.0)


def test_mlp_actor_is_bounded():
    actor = MLPActor(1, 2, hidden=16, a_max=0.5)
    s = torch.linspace(-50, 50, 101)[:, None]
    c = torch.zeros(101, 2)
    c[:, 0] = 1
    with torch.no_grad():
        assert torch.all(actor(s, c).abs() <= 0.5)


def test_td3_smoke_run():
    env = SwitchingLQ(name="smoke", horizon=20)
    cfg = TD3Config(total_steps=800, warmup=200, batch=32, n_envs=4, eval_every=400, hidden=16)

    def make_actor(states, regimes):
        protos = np.stack([np.sort(states[regimes == i])[:: max(1, (regimes == i).sum() // 4)][:4] for i in range(2)])
        return TorchPrototypeActor(protos, tau=0.25, mean=np.array([states.mean()]), std=np.array([states.std()]))

    actor, info = train_td3(env, make_actor, cfg, seed=0, eval_fn=lambda a: 0.0, log=lambda m: None)
    assert info["updates"] > 0 and len(info["history"]) >= 1
    res = rollout(env, make_tape(env, 16, seed=1), actor_policy(actor, 2), oracle=True, track_delays=False)
    assert np.isfinite(res.mean)
