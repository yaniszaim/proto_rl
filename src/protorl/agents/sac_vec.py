"""SAC for vectorised environments (plan S2: the exact-belief learners trained with SAC as well as TD3).

Same environment interface and replay as td3_vec (reset/observe/step callables, one update per transition, time-limit
ends not terminal) and the same actors: any deterministic actor (td3_vec.MLPPolicy, ProjectedCasePolicy) gives the
mode of the policy, and SquashedGaussian adds a state-dependent spread in the pre-tanh space,
    a = a_max * tanh(atanh(a_det(o) / a_max) + std(o) * eps),
so a case library's deterministic action (used at test time) is still an exact combination of its cases. Twin
critics, no actor target, entropy temperature tuned to a target entropy of -A (Haarnoja et al., 2018). Rewards are
the negative costs times `reward_scale` (tuned in S2, as the 8x wrong-way penalty makes rewards large).
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from ..utils.device import cpu_copy, soft_update, train_device
from .td3_vec import CasePolicy, Critic, ProjectedCasePolicy


@dataclass
class VecSACConfig:
    total_steps: int = 100_000
    n_env: int = 16
    horizon: int = 200
    warmup: int = 5_000
    batch: int = 256
    lr_actor: float = 3e-4
    lr_critic: float = 3e-4
    lr_alpha: float = 3e-4
    gamma: float = 0.99
    polyak: float = 0.005
    hidden: int = 256
    init_alpha: float = 0.1
    target_entropy: float | None = None     # default -A
    reward_scale: float = 1.0
    refresh_steps: tuple = ()
    refresh_window: int = 20_000
    eval_every: int = 20_000


class SquashedGaussian(nn.Module):
    """A stochastic policy around a deterministic actor. forward(o) is the deterministic action (the mode), so
    rollouts, saving and the rules treat it exactly as a TD3 actor."""

    def __init__(self, base: nn.Module, d: int, A: int, a_max: float, mean, std, hidden: int = 256):
        super().__init__()
        self.base = base
        self.std_net = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, A))
        self.register_buffer("o_mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("o_std", torch.as_tensor(std, dtype=torch.float32))
        self.a_max, self.A = float(a_max), A

    def forward(self, o):
        return self.base(o)

    def sample(self, o):
        a_det = self.base(o)
        pre = torch.atanh((a_det / self.a_max).clamp(-0.999, 0.999))
        log_std = self.std_net((o - self.o_mean) / self.o_std).clamp(-5.0, 2.0)
        std = log_std.exp()
        u = pre + std * torch.randn_like(pre)
        a = self.a_max * torch.tanh(u)
        logp = (-0.5 * ((u - pre) / std) ** 2 - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)
        logp = logp - torch.log(self.a_max * (1 - torch.tanh(u) ** 2) + 1e-6).sum(-1)
        return a, logp


def train_sac_vec(reset, observe, step, make_actor, A: int, a_max: float, cfg: VecSACConfig, seed: int,
                  eval_fn=None, log=None):
    """Returns (actor, info): the SquashedGaussian (its forward is the deterministic action), on the CPU.
    `make_actor(obs_sample)` builds the deterministic base actor from warm-up observations, as in td3_vec."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    dev = train_device()
    n = cfg.n_env
    state = reset(n, rng)
    obs = observe(state)
    d = obs.shape[1]
    cap = cfg.total_steps
    O, Aa, C, O2 = (np.zeros((cap, d), np.float32), np.zeros((cap, A), np.float32), np.zeros(cap, np.float32),
                    np.zeros((cap, d), np.float32))
    ptr, t_ep, actor, hist, t0 = 0, 0, None, [], time.time()
    critic = critic_t = opt_a = opt_c = opt_al = log_alpha = None
    target_H = -float(A) if cfg.target_entropy is None else float(cfg.target_entropy)
    refresh = sorted(cfg.refresh_steps)
    n_up = 0
    while ptr + n <= cap:
        if ptr < cfg.warmup or actor is None:
            a = rng.uniform(-a_max, a_max, (n, A))
        else:
            with torch.no_grad():
                a = actor.sample(torch.as_tensor(obs, dtype=torch.float32, device=dev))[0].cpu().numpy()
        state, cost = step(state, a, rng)
        obs2 = observe(state)
        O[ptr:ptr + n], Aa[ptr:ptr + n], C[ptr:ptr + n], O2[ptr:ptr + n] = obs, a, cost, obs2
        ptr += n
        t_ep += 1
        obs = obs2
        if t_ep == cfg.horizon:
            state, t_ep = reset(n, rng), 0
            obs = observe(state)
        if actor is None and ptr >= cfg.warmup:
            m, s = O[:ptr].mean(0), O[:ptr].std(0) + 1e-6
            actor = SquashedGaussian(make_actor(O[:ptr]), d, A, a_max, m, s, cfg.hidden).to(dev)
            critic = Critic(d, A, cfg.hidden).to(dev)
            critic_t = copy.deepcopy(critic)
            log_alpha = torch.tensor(math.log(cfg.init_alpha), device=dev, requires_grad=True)
            opt_a = torch.optim.Adam(actor.parameters(), lr=cfg.lr_actor)
            opt_c = torch.optim.Adam(critic.parameters(), lr=cfg.lr_critic)
            opt_al = torch.optim.Adam([log_alpha], lr=cfg.lr_alpha)
        if actor is None:
            continue
        if refresh and ptr >= refresh[0] and isinstance(actor.base, (CasePolicy, ProjectedCasePolicy)):
            refresh.pop(0)
            from ..actors import extract_medoids
            recent = O[max(0, ptr - cfg.refresh_window):ptr].astype(float)
            actor = actor.cpu()
            z = (recent - recent.mean(0)) / (recent.std(0) + 1e-8)
            K = actor.base.lib.states.shape[1] if isinstance(actor.base, CasePolicy) else len(actor.base.cases)
            actor.base = actor.base.rebuilt(recent[extract_medoids(z, K, seed=seed + ptr)])
            actor = actor.to(dev)
            opt_a = torch.optim.Adam(actor.parameters(), lr=cfg.lr_actor)
        for _ in range(n):
            idx = rng.integers(0, ptr, cfg.batch)
            o, aa = torch.as_tensor(O[idx], device=dev), torch.as_tensor(Aa[idx], device=dev)
            r, o2 = -cfg.reward_scale * torch.as_tensor(C[idx], device=dev), torch.as_tensor(O2[idx], device=dev)
            alpha = log_alpha.exp().detach()
            with torch.no_grad():
                a2, logp2 = actor.sample(o2)
                q1t, q2t = critic_t(o2, a2)
                y = r + cfg.gamma * (torch.minimum(q1t, q2t) - alpha * logp2)
            q1, q2 = critic(o, aa)
            loss_c = ((q1 - y) ** 2).mean() + ((q2 - y) ** 2).mean()
            opt_c.zero_grad(); loss_c.backward(); opt_c.step()
            a_new, logp = actor.sample(o)
            q1n, q2n = critic(o, a_new)
            loss_a = (alpha * logp - torch.minimum(q1n, q2n)).mean()
            opt_a.zero_grad(); loss_a.backward(); opt_a.step()
            loss_al = -(log_alpha * (logp.detach() + target_H)).mean()
            opt_al.zero_grad(); loss_al.backward(); opt_al.step()
            n_up += 1
            with torch.no_grad():
                soft_update(critic, critic_t, cfg.polyak, dev)
        if eval_fn is not None and ptr % cfg.eval_every < n:
            val = float(eval_fn(cpu_copy(actor, dev)))
            hist.append({"steps": ptr, "eval": val, "secs": time.time() - t0, "alpha": float(log_alpha.detach().exp())})
            if log:
                log(f"    step {ptr:7d}  eval {val:.2f}  alpha {float(log_alpha.detach().exp()):.3f}  ({time.time() - t0:.0f}s)")
    return actor.cpu(), {"history": hist, "secs": time.time() - t0, "updates": n_up,
                         "alpha": float(log_alpha.detach().exp()) if log_alpha is not None else None}
