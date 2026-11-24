"""SAC for vectorised environments (agents/sac_vec.py): it learns a simple bandit with either actor, its deterministic
action is the base actor's, and it is deterministic on the CPU."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from protorl.actors import extract_medoids
from protorl.agents.sac_vec import SquashedGaussian, VecSACConfig, train_sac_vec
from protorl.agents.td3_vec import MLPPolicy, ProjectedCasePolicy

TARGET = np.array([0.5, -0.3])


def bandit():
    def reset(n, rng):
        return {"o": rng.normal(0, 1, (n, 3))}

    def observe(s):
        return s["o"].copy()

    def step(s, a, rng):
        return {"o": rng.normal(0, 1, s["o"].shape)}, ((a - TARGET) ** 2).sum(1)
    return reset, observe, step


CFG = VecSACConfig(total_steps=4000, n_env=8, horizon=10, warmup=400, batch=64, hidden=32, gamma=0.0,
                   lr_actor=3e-3, lr_critic=3e-3, eval_every=10**9)


@pytest.mark.parametrize("kind", ["mlp", "cases"])
def test_sac_learns_bandit(kind, monkeypatch):
    monkeypatch.delenv("PROTORL_DEVICE", raising=False)
    torch.set_num_threads(1)
    if kind == "mlp":
        make = lambda O: MLPPolicy(O.shape[1], 2, 1.0, hidden=32, mean=O.mean(0), std=O.std(0) + 1e-6)
    else:
        def make(O):
            m, s = O.mean(0), O.std(0) + 1e-6
            return ProjectedCasePolicy(O[extract_medoids((O - m) / s, 4, seed=0)], 1.0, mean=m, std=s, A=2, latent=4, hidden=8)
    actor, info = train_sac_vec(*bandit(), make, 2, 1.0, CFG, seed=0)
    assert isinstance(actor, SquashedGaussian)
    with torch.no_grad():
        a = actor(torch.as_tensor(np.random.default_rng(1).normal(0, 1, (64, 3)), dtype=torch.float32)).numpy()
    assert np.abs(a.mean(0) - TARGET).max() < 0.15, a.mean(0)
    assert torch.allclose(actor(torch.zeros(2, 3)), actor.base(torch.zeros(2, 3)))


def test_sac_deterministic_on_cpu(monkeypatch):
    monkeypatch.delenv("PROTORL_DEVICE", raising=False)
    torch.set_num_threads(1)
    cfg = VecSACConfig(**{**CFG.__dict__, "total_steps": 1200})
    make = lambda O: MLPPolicy(O.shape[1], 2, 1.0, hidden=32, mean=O.mean(0), std=O.std(0) + 1e-6)
    a1, _ = train_sac_vec(*bandit(), make, 2, 1.0, cfg, seed=3)
    a2, _ = train_sac_vec(*bandit(), make, 2, 1.0, cfg, seed=3)
    assert all(torch.equal(p, q) for p, q in zip(a1.state_dict().values(), a2.state_dict().values()))


ACCEL = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else None)


@pytest.mark.skipif(ACCEL is None, reason="no GPU")
def test_sac_gpu_path(monkeypatch):
    monkeypatch.setenv("PROTORL_DEVICE", ACCEL)
    cfg = VecSACConfig(**{**CFG.__dict__, "total_steps": 1200})
    make = lambda O: MLPPolicy(O.shape[1], 2, 1.0, hidden=32, mean=O.mean(0), std=O.std(0) + 1e-6)
    actor, _ = train_sac_vec(*bandit(), make, 2, 1.0, cfg, seed=3)
    assert all(p.device.type == "cpu" for p in actor.parameters())
