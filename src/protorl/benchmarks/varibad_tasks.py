"""Vectorised task environments for VariBAD-PPO (agents/varibad_ppo.py) and its evaluation.

  SwitchingTaskEnv  our worlds (benchmarks/cheetah_switch.py, ant_dir.py): one 1,000-step episode per task draw, the
                    direction switching inside it; the agent's reward input is the noisy direction signal y, the
                    policy is trained on the true reward; actions are clipped to [-1, 1] as for every learner here
  CheetahDirBAMDP   VariBAD's own HalfCheetah-Dir protocol (environments/mujoco/half_cheetah_dir.py): a direction in
                    {-1, +1} per task, 200-step rollouts, two rollouts per task, reward = direction x forward velocity
                    - 0.05 ||a||^2 (the control cost on the raw action, physics on the clipped one, as MuJoCo's control
                    range does), observed exactly. Used only for the reproduction check.
Interface: n, obs_dim, act_dim, task_dim, horizon, rollouts_per_task, reset_task(rng), reset(rng) -> obs,
step(a, rng) -> (obs, reward, signal), task().
"""
from __future__ import annotations

import numpy as np


class SwitchingTaskEnv:
    def __init__(self, robot: str, cfg, n: int):
        self.robot, self.cfg, self.n = robot, cfg, n
        if robot == "cheetah":
            from .cheetah_switch import CheetahBatch
            self.batch, self.obs_dim, self.act_dim, self.R = CheetahBatch(cfg, n), 17, 6, 2
        else:
            from .ant_dir import AntBatch
            self.batch, self.obs_dim, self.act_dim, self.R = AntBatch(cfg, n), 27, 8, cfg.R
        self.task_dim = 1 if robot == "cheetah" else self.R
        self.horizon, self.rollouts_per_task = cfg.horizon, 1

    def reset_task(self, rng) -> None:
        pass                                   # the direction is drawn at reset and switches inside the episode

    def reset(self, rng) -> np.ndarray:
        return self.batch.reset(rng.integers(0, 2**31 - 1, self.n), rng.integers(0, self.R, self.n)).copy()

    def step(self, a, rng):
        a = np.clip(a, -1.0, 1.0)
        eps = rng.normal(0, 1, self.n)
        if self.robot == "cheetah":
            from .cheetah_switch import SIGNS
            z = self.batch.z.copy()
            r, v = self.batch.step(a, eps, rng.random(self.n), fixed=False)
            y = SIGNS[z] * v + self.cfg.sigma * eps
        else:
            r, v, y = self.batch.step(a, eps, rng.random(self.n), fixed=False, jump_u=rng.random(self.n))
        return self.batch.obs.copy(), r, y

    def task(self) -> np.ndarray:
        z = self.batch.z
        if self.robot == "cheetah":
            return np.where(z == 0, 1.0, -1.0)[:, None]
        return np.eye(self.R)[z]


class CheetahDirBAMDP:
    def __init__(self, n: int, horizon: int = 200, rollouts_per_task: int = 2):
        import gymnasium as gym
        self.envs = [gym.make("HalfCheetah-v5") for _ in range(n)]
        self.n, self.obs_dim, self.act_dim, self.task_dim = n, 17, 6, 1
        self.horizon, self.rollouts_per_task = horizon, rollouts_per_task
        self.dirs = np.ones(n)

    def reset_task(self, rng) -> None:
        self.dirs = rng.choice([-1.0, 1.0], self.n)

    def reset(self, rng) -> np.ndarray:
        return np.stack([e.reset(seed=int(s))[0] for e, s in zip(self.envs, rng.integers(0, 2**31 - 1, self.n))])

    def step(self, a, rng):
        a = np.asarray(a, dtype=float)
        out = [e.step(np.clip(ai, -1.0, 1.0)) for e, ai in zip(self.envs, a)]
        v = np.array([o[4]["x_velocity"] for o in out])
        r = self.dirs * v - 0.05 * (a ** 2).sum(1)
        return np.stack([o[0] for o in out]), r, r

    def task(self) -> np.ndarray:
        return self.dirs[:, None].copy()


def varibad_rollout(robot: str, cfg, tape, agent) -> np.ndarray:
    """Return per test episode of a VariBAD agent on our tape, deterministic actions (the policy mean, as every learner
    is scored); the encoder sees each transition's action, next observation and signal."""
    import torch
    env = SwitchingTaskEnv(robot, cfg, tape.n)
    obs = env.batch.reset(tape.reset_seeds, tape.z[0]).copy()
    with torch.no_grad():
        h, c = agent.start(tape.n, torch.device("cpu"))
        ret = np.zeros(tape.n)
        for t in range(cfg.horizon):
            env.batch.z = tape.z[t].copy()
            if agent.task_input:
                c = torch.as_tensor(env.task(), dtype=torch.float32)
            _, mean, _ = agent.pol(torch.as_tensor(obs, dtype=torch.float32), c)
            a = mean.numpy().astype(float)
            a_env = np.clip(a, -1.0, 1.0)
            if robot == "cheetah":
                from .cheetah_switch import SIGNS
                r, v = env.batch.step(a_env, tape.eps[t], None, fixed=True)
                y = SIGNS[tape.z[t]] * v + cfg.sigma * tape.eps[t]
            else:
                r, v, y = env.batch.step(a_env, tape.eps[t], None, fixed=True)
            ret += r
            obs = env.batch.obs.copy()
            if not agent.task_input:
                h, c = agent.update(h, torch.as_tensor(a, dtype=torch.float32), torch.as_tensor(obs, dtype=torch.float32),
                                    torch.as_tensor(y, dtype=torch.float32)[:, None])
    return ret


def bamdp_eval(agent, n_tasks: int, seed: int, horizon: int = 200, rollouts: int = 2) -> list[float]:
    """VariBAD's evaluation on its own benchmark: mean return of each rollout (1st, 2nd) over new tasks, the policy
    mean as action, the encoder carried across the rollouts of a task."""
    import torch
    rng = np.random.default_rng(seed)
    env = CheetahDirBAMDP(n_tasks, horizon, rollouts)
    env.reset_task(rng)
    out = []
    with torch.no_grad():
        h, c = agent.start(n_tasks, torch.device("cpu"))
        for k in range(rollouts):
            obs, ret = env.reset(rng), np.zeros(n_tasks)
            for t in range(horizon):
                if agent.task_input:
                    c = torch.as_tensor(env.task(), dtype=torch.float32)
                _, mean, _ = agent.pol(torch.as_tensor(obs, dtype=torch.float32), c)
                a = mean.numpy().astype(float)
                obs, r, sig = env.step(a, rng)
                ret += r
                if not agent.task_input:
                    h, c = agent.update(h, torch.as_tensor(a, dtype=torch.float32), torch.as_tensor(obs, dtype=torch.float32),
                                        torch.as_tensor(sig, dtype=torch.float32)[:, None])
            out.append(float(ret.mean()))
    return out
