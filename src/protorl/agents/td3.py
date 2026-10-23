"""TD3 (Fujimoto, van Hoof and Meger, 2018) for SwitchingLQ worlds, with a pluggable actor.

The actor maps (state s, decision weights c) to a bounded action: the prototype actor (one
library of real cases per regime) or the MLP baseline. In condition Z (regime known), c is the
one-hot true regime, and the critic sees the same one-hot vector.

Episodes are truncated at the horizon and the critic bootstraps through the truncation (time-limit
handling), so the learned policy is stationary. I4 checked that the stationary oracle is within
0.001% of the time-varying one, so nothing is lost by leaving time out of the state.

Prototype actors need real states before they exist: the actor is built by `make_actor` from the
warm-up data (states visited under uniform random actions, with their regime labels).
"""
from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class TD3Config:
    total_steps: int = 200_000      # environment steps, warm-up included
    warmup: int = 10_000            # uniform random actions; prototypes are extracted from these states
    batch: int = 256
    lr_actor: float = 3e-4
    lr_critic: float = 3e-4
    gamma: float = 0.99
    polyak: float = 0.005
    policy_noise: float = 0.2       # target smoothing noise (fraction of a_max)
    noise_clip: float = 0.5
    expl_noise: float = 0.1         # exploration noise (fraction of a_max)
    policy_delay: int = 2
    hidden: int = 128
    n_envs: int = 4                 # parallel episodes for data collection; one update per transition
    reward_scale: float = 1.0
    eval_every: int = 20_000
    refresh_steps: tuple = ()       # steps at which prototype cases are re-drawn from recently visited states
    refresh_window: int = 20_000    # how many recent transitions the new cases are drawn from


class TwinCritic(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128):
        super().__init__()

        def mlp():
            return nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1))
        self.q1, self.q2 = mlp(), mlp()

    def forward(self, s, c, a):
        z = torch.cat([s, c, a[:, None]], dim=-1)
        return self.q1(z).squeeze(-1), self.q2(z).squeeze(-1)

    def q1_only(self, s, c, a):
        return self.q1(torch.cat([s, c, a[:, None]], dim=-1)).squeeze(-1)


class Replay:
    def __init__(self, capacity: int, R: int):
        self.s = np.zeros((capacity, 1), np.float32)
        self.c = np.zeros((capacity, R), np.float32)
        self.a = np.zeros(capacity, np.float32)
        self.r = np.zeros(capacity, np.float32)
        self.s2 = np.zeros((capacity, 1), np.float32)
        self.c2 = np.zeros((capacity, R), np.float32)
        self.n, self.cap = 0, capacity

    def add(self, s, c, a, r, s2, c2):
        k = len(s)
        idx = np.arange(self.n, self.n + k) % self.cap
        self.s[idx, 0], self.c[idx], self.a[idx], self.r[idx], self.s2[idx, 0], self.c2[idx] = s, c, a, r, s2, c2
        self.n += k

    def sample(self, rng: np.random.Generator, batch: int):
        i = rng.integers(0, min(self.n, self.cap), batch)
        return tuple(torch.from_numpy(v[i]) for v in (self.s, self.c, self.a, self.r, self.s2, self.c2))


def _onehot(z: np.ndarray, R: int) -> np.ndarray:
    out = np.zeros((len(z), R), np.float32)
    out[np.arange(len(z)), z] = 1.0
    return out


def refresh_prototype_actor(actor, make_actor, states: np.ndarray, labels: np.ndarray):
    """Re-draw the cases from recently visited states, keeping the policy: each new case starts with
    the action the old library recommends at its state. Non-prototype actors are returned unchanged."""
    if not hasattr(actor, "theta"):
        return actor
    new = make_actor(states, labels)
    with torch.no_grad():
        mu_old = actor.recommendations(new.states.reshape(-1, new.states.shape[-1]))      # (R*K, R)
        R, K = new.states.shape[:2]
        target = torch.stack([mu_old[i * K:(i + 1) * K, i] for i in range(R)])            # (R, K)
        new.theta.copy_(torch.atanh((target / new.a_max).clamp(-0.995, 0.995)))
        if hasattr(actor, "gate"):                         # gated libraries: keep the learned gate and its scaling
            new.gate.load_state_dict(actor.gate.state_dict())
            new.mean.copy_(actor.mean)
            new.std.copy_(actor.std)
    return new


def train_td3(env, make_actor, cfg: TD3Config, seed: int, eval_fn=None, log=print):
    """Train in condition Z. Returns (actor, history). `make_actor(states, regimes)` builds the actor
    from the warm-up data; `eval_fn(actor) -> float` (optional) is called every `cfg.eval_every` steps."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    R, H, n_env, a_max = env.R, env.horizon, cfg.n_envs, env.a_max
    T = env.T_arr
    buf = Replay(cfg.total_steps + n_env, R)

    def reset(k):
        return rng.uniform(env.x0_low, env.x0_high, k), rng.choice(R, size=k, p=env.initial_belief())

    x, z = reset(n_env)
    t = np.zeros(n_env, dtype=int)
    warm_s, warm_z = [], []
    actor = actor_t = critic = critic_t = opt_a = opt_c = None
    s_scale = 1.0
    hist = []
    n_updates, t0 = 0, time.time()
    steps, n_refreshed = 0, 0
    while steps < cfg.total_steps:
        c = _onehot(z, R)
        if actor is None:
            a = rng.uniform(-a_max, a_max, n_env)
        else:
            with torch.no_grad():
                a = actor(torch.as_tensor(x[:, None], dtype=torch.float32), torch.from_numpy(c)).numpy()
            a = np.clip(a + cfg.expl_noise * a_max * rng.standard_normal(n_env), -a_max, a_max)
        x2, cost = env.step(x, a, z, rng.standard_normal(n_env))
        z2 = np.minimum((rng.random(n_env)[:, None] > np.cumsum(T[z], axis=1)).sum(1), R - 1)
        buf.add(x, c, a, -cfg.reward_scale * cost, x2, _onehot(z2, R))
        if actor is None:
            warm_s.append(x.copy()); warm_z.append(z.copy())
        x, z, t = x2, z2, t + 1
        done = t >= H
        if done.any():
            k = int(done.sum())
            x[done], z[done] = reset(k)
            t[done] = 0
        steps += n_env

        if actor is not None and n_refreshed < len(cfg.refresh_steps) and steps >= cfg.refresh_steps[n_refreshed]:
            lo = max(0, buf.n - cfg.refresh_window)
            actor = refresh_prototype_actor(actor, make_actor, buf.s[lo:buf.n, 0].astype(float),
                                            buf.c[lo:buf.n].argmax(1))
            actor_t = copy.deepcopy(actor)
            for p in actor_t.parameters():
                p.requires_grad_(False)
            opt_a = torch.optim.Adam(actor.parameters(), lr=cfg.lr_actor)
            n_refreshed += 1
        if actor is None and steps >= cfg.warmup:
            ws, wz = np.concatenate(warm_s), np.concatenate(warm_z)
            s_scale = float(ws.std())
            actor = make_actor(ws, wz)
            actor_t = copy.deepcopy(actor)
            for p in actor_t.parameters():
                p.requires_grad_(False)
            critic = TwinCritic(1 + R + 1, cfg.hidden)
            critic_t = copy.deepcopy(critic)
            for p in critic_t.parameters():
                p.requires_grad_(False)
            opt_a = torch.optim.Adam(actor.parameters(), lr=cfg.lr_actor)
            opt_c = torch.optim.Adam(critic.parameters(), lr=cfg.lr_critic)
            continue
        if actor is None:
            continue

        for _ in range(n_env):
            s, cc, aa, r, s2, cc2 = buf.sample(rng, cfg.batch)
            sn, s2n = s / s_scale, s2 / s_scale            # critic input scaling (fixed after warm-up)
            with torch.no_grad():
                noise = (cfg.policy_noise * a_max * torch.randn_like(aa)).clamp(-cfg.noise_clip * a_max,
                                                                               cfg.noise_clip * a_max)
                a2 = (actor_t(s2, cc2) + noise).clamp(-a_max, a_max)
                q1t, q2t = critic_t(s2n, cc2, a2)
                y = r + cfg.gamma * torch.minimum(q1t, q2t)
            q1, q2 = critic(sn, cc, aa)
            loss_c = F.mse_loss(q1, y) + F.mse_loss(q2, y)
            opt_c.zero_grad(set_to_none=True)
            loss_c.backward()
            opt_c.step()
            n_updates += 1
            if n_updates % cfg.policy_delay == 0:
                loss_a = -critic.q1_only(sn, cc, actor(s, cc)).mean()
                opt_a.zero_grad(set_to_none=True)
                loss_a.backward()
                opt_a.step()
                with torch.no_grad():
                    for net, tgt in ((actor, actor_t), (critic, critic_t)):
                        for p, pt in zip(net.parameters(), tgt.parameters()):
                            pt.mul_(1 - cfg.polyak).add_(cfg.polyak * p)
        if eval_fn is not None and (steps // n_env) % (cfg.eval_every // n_env) == 0:
            val = float(eval_fn(actor))
            hist.append({"steps": steps, "eval": val, "secs": time.time() - t0})
            log(f"    step {steps:7d}  eval {val:.4f}  ({time.time() - t0:.0f}s)")
    return actor, {"history": hist, "config": asdict(cfg), "s_scale": s_scale, "updates": n_updates,
                   "secs": time.time() - t0}


def actor_policy(actor, R: int):
    """Wrap a trained actor as a regime-known policy for `rollout(..., oracle=True)`."""
    def act(t, x, b, z):
        with torch.no_grad():
            return actor(torch.as_tensor(np.asarray(x)[:, None], dtype=torch.float32),
                         torch.from_numpy(_onehot(np.asarray(z), R))).numpy().astype(float)
    return act
