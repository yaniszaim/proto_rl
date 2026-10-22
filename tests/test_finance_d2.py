"""Stage D2 pieces: the volatility-regime world and the regime-aware ProtoHedge agent."""
from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from protorl.finance import RegimeVolConfig, RegimeVolWorld

try:
    from protorl.finance import deephedging_modules
    agents_m, gym_m, obj_m, trainer_m, base_m = deephedging_modules()
    HAVE_DH = True
except ImportError:
    HAVE_DH = False


def test_world_layout_and_informative_belief():
    w = RegimeVolWorld(RegimeVolConfig(n_samples=3000, seed=0))
    m, f = w.torch_data["market"], w.torch_data["features"]["per_step"]
    N, H = 3000, w.cfg.steps
    assert m["hedges"].shape == (N, H, 1) and m["payoff"].shape == (N,)
    assert f["belief"].shape == (N, H) and np.all((f["belief"] >= 0) & (f["belief"] <= 1))
    d = w.details
    assert d["belief"][d["regime"] == 1].mean() > d["belief"][d["regime"] == 0].mean() + 0.4
    assert np.allclose(m["hedges"][:, :, 0], d["spot"][:, -1:] - d["spot"][:, :-1], atol=1e-5)   # trade-to-terminal


def test_belief_is_causal():
    from protorl.finance.regime_world import regime_belief
    cfg = RegimeVolConfig()
    rng = np.random.default_rng(3)
    r = rng.normal(0, 0.015, (20, 40))
    b = regime_belief(r, cfg)
    r2 = r.copy()
    r2[:, 25] += 0.08                                  # a large shock on day 25
    b2 = regime_belief(r2, cfg)
    assert np.allclose(b[:, :26], b2[:, :26])          # beliefs up to and including day 25 cannot see it
    assert np.all(b2[:, 26] > b[:, 26])                # the day after, the volatile regime is more likely


@pytest.mark.skipif(not HAVE_DH, reason="Deep Hedging code not available")
def test_regime_agent_decomposes_exactly():
    from protorl.finance.regime_agents import RegimeProtoHedgeAgent
    rng = np.random.default_rng(0)
    libs = [agents_m.ProtoHedgeAgent(input_dim=3, num_prototypes=4, output_dim=1,
                                     prototype_init=rng.normal(0, 1, (4, 3)).astype(np.float32)) for _ in range(2)]
    for rule in ("stakes", "avg", "map"):
        agent = RegimeProtoHedgeAgent(libs, rule, stakes=[0.2, 0.8])
        x = torch.tensor(np.c_[rng.normal(0, 1, (64, 3)), rng.uniform(0, 1, 64)], dtype=torch.float32)
        with torch.no_grad():
            a, c = agent(x, return_weights=True)
            mus = torch.stack([lib(x[:, :3]) for lib in libs], -1)
        assert torch.allclose(a, (mus * c.unsqueeze(-2)).sum(-1), atol=1e-6)
        assert torch.allclose(c.sum(-1), torch.ones(64))
        if rule == "stakes":
            p = x[:, 3]
            c0 = (1 - p) * 0.2 / ((1 - p) * 0.2 + p * 0.8)
            assert torch.allclose(c[:, 0], c0, atol=1e-6)


@pytest.mark.skipif(not HAVE_DH, reason="Deep Hedging code not available")
def test_regime_agent_trains_in_the_existing_gym():
    from protorl.finance.regime_agents import RegimeProtoHedgeAgent
    w = RegimeVolWorld(RegimeVolConfig(n_samples=256, seed=1))
    data = base_m.torchCast(w.torch_data)
    rng = np.random.default_rng(0)
    libs = [agents_m.ProtoHedgeAgent(input_dim=3, num_prototypes=4, output_dim=1,
                                     prototype_init=rng.normal(0, 1, (4, 3)).astype(np.float32)) for _ in range(2)]
    agent = RegimeProtoHedgeAgent(libs, "stakes", w.cfg.stakes)
    gym = gym_m.DeepHedgingGymTorch(agent=agent, objective=obj_m.HedgingObjective("cvar", 1.0),
                                    feature_names=["delta", "price", "time_left", "belief"])
    trainer = trainer_m.TrainerTorch(gym, lr=1e-3)
    trainer.train(train_data=data, val_data=data, train_weights=w.sample_weights, val_weights=w.sample_weights,
                  n_epochs=2, epoch_refresh=1)
    with torch.no_grad():
        assert torch.isfinite(gym(data)["loss"])
