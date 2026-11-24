"""VariBAD-PPO (agents/varibad_ppo.py): runs on both task environments and returns a CPU agent; on a toy task whose
direction is revealed only by the reward, it learns to infer the direction (near the expert that is told it), which
a policy without the latent cannot do."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from protorl.agents.varibad_ppo import OFFICIAL, VariBADPPOConfig, train_varibad_ppo


class ToyDir:
    """obs carries nothing; reward = d * a_0 - 0.1 a_0^2 for a hidden d in {-1, +1}, observed as the signal."""

    def __init__(self, n, horizon=10, rollouts=2):
        self.n, self.obs_dim, self.act_dim, self.task_dim = n, 1, 1, 1
        self.horizon, self.rollouts_per_task, self.d = horizon, rollouts, np.ones(n)

    def reset_task(self, rng):
        self.d = rng.choice([-1.0, 1.0], self.n)

    def reset(self, rng):
        return np.zeros((self.n, 1))

    def step(self, a, rng):
        a0 = np.clip(a[:, 0], -1, 1)
        r = self.d * a0 - 0.1 * a0 ** 2
        return np.zeros((self.n, 1)), r, r

    def task(self):
        return self.d[:, None].copy()


def toy_return(agent, n=200, seed=5):
    rng = np.random.default_rng(seed)
    env = ToyDir(n)
    env.reset_task(rng)
    with torch.no_grad():
        h, c = agent.start(n, torch.device("cpu"))
        tot = 0.0
        for k in range(env.rollouts_per_task):
            obs = env.reset(rng)
            for t in range(env.horizon):
                if agent.task_input:
                    c = torch.as_tensor(env.task(), dtype=torch.float32)
                _, mean, _ = agent.pol(torch.as_tensor(obs, dtype=torch.float32), c)
                a = mean.numpy().astype(float)
                obs, r, sig = env.step(a, rng)
                tot += r.mean()
                if not agent.task_input:
                    h, c = agent.update(h, torch.as_tensor(a, dtype=torch.float32), torch.as_tensor(obs, dtype=torch.float32),
                                        torch.as_tensor(sig, dtype=torch.float32)[:, None])
    return tot


TOY = VariBADPPOConfig(num_frames=60_000, n_env=16, num_steps=40, ppo_epochs=4, ppo_minibatch=2, lr_policy=3e-3,
                       precollect=200, vae_buffer_transitions=20_000, subsample_elbos=10, subsample_decodes=10,
                       tbptt=10, gamma=0.9)


def test_varibad_infers_the_hidden_direction(monkeypatch):
    monkeypatch.delenv("PROTORL_DEVICE", raising=False)
    torch.set_num_threads(1)
    vb, _ = train_varibad_ppo(ToyDir(16), TOY, seed=0)
    ex, _ = train_varibad_ppo(ToyDir(16), VariBADPPOConfig(**{**TOY.__dict__, "task_input": True}), seed=0)
    r_vb, r_ex = toy_return(vb), toy_return(ex)
    # the expert earns about 0.9 per step (20 steps); without the direction the best is 0
    assert r_ex > 15.0, r_ex
    assert r_vb > 0.75 * r_ex, (r_vb, r_ex)
    assert all(p.device.type == "cpu" for p in vb.parameters())


@pytest.mark.parametrize("robot", ["cheetah", "ant"])
def test_varibad_runs_on_switching_worlds(robot, monkeypatch):
    monkeypatch.delenv("PROTORL_DEVICE", raising=False)
    from protorl.benchmarks.varibad_tasks import SwitchingTaskEnv, varibad_rollout
    if robot == "cheetah":
        from protorl.benchmarks.cheetah_switch import CheetahSwitch, make_cheetah_tape
        cfg = CheetahSwitch(sigma=10.0, wrong_way=(1.0, 8.0), horizon=30)
        tape = make_cheetah_tape(cfg, 2, seed=1)
    else:
        from protorl.benchmarks.ant_dir import AntDir, make_ant_tape
        cfg = AntDir(sigma=5.0, wrong_way=(1.0, 8.0, 1.0, 1.0), horizon=30)
        tape = make_ant_tape(cfg, 2, seed=1)
    c = VariBADPPOConfig(**{**OFFICIAL[robot], "num_frames": 480, "n_env": 4, "num_steps": 40, "ppo_minibatch": 1,
                            "precollect": 100, "vae_buffer_transitions": 400, "subsample_elbos": 5, "subsample_decodes": 5})
    agent, info = train_varibad_ppo(SwitchingTaskEnv(robot, cfg, 4), c, seed=0)
    ret = varibad_rollout(robot, cfg, tape, agent)
    assert ret.shape == (2,) and np.isfinite(ret).all()


def test_bamdp_reproduction_env_runs(monkeypatch):
    monkeypatch.delenv("PROTORL_DEVICE", raising=False)
    from protorl.benchmarks.varibad_tasks import CheetahDirBAMDP, bamdp_eval
    c = VariBADPPOConfig(num_frames=320, n_env=4, num_steps=40, ppo_epochs=1, ppo_minibatch=1, precollect=100,
                         vae_buffer_transitions=400, subsample_elbos=5, subsample_decodes=5)
    agent, _ = train_varibad_ppo(CheetahDirBAMDP(4, horizon=20, rollouts_per_task=2), c, seed=0)
    r1, r2 = bamdp_eval(agent, 3, seed=2, horizon=20)
    assert np.isfinite([r1, r2]).all()


ACCEL = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else None)


@pytest.mark.skipif(ACCEL is None, reason="no GPU")
def test_varibad_gpu_path(monkeypatch):
    monkeypatch.setenv("PROTORL_DEVICE", ACCEL)
    agent, _ = train_varibad_ppo(ToyDir(16), VariBADPPOConfig(**{**TOY.__dict__, "num_frames": 3_200}), seed=0)
    assert all(p.device.type == "cpu" for p in agent.parameters())
    assert np.isfinite(toy_return(agent, n=10))
