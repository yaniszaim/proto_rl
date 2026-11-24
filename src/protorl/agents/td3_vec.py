"""TD3 for vectorised environments with vector observations (stage X benchmarks).

The environment is given as three callables on a batch of parallel episodes:
    reset(n, rng) -> state,     observe(state) -> obs (n, d),     step(state, action, rng) -> (state, cost (n,))
with a fixed horizon; time-limit ends are not terminal (the critic bootstraps through them). The actor is any module
mapping observations to bounded actions, shape (n, A). Prototype actors can have their cases re-drawn from recently
visited observations (recipe R1 of stage B), keeping the current policy at the new cases.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from ..utils.device import cpu_copy, soft_update, train_device


@dataclass
class VecTD3Config:
    total_steps: int = 100_000          # environment transitions, summed over parallel episodes
    n_env: int = 16
    horizon: int = 200
    warmup: int = 5_000
    batch: int = 256
    lr_actor: float = 1e-3
    lr_critic: float = 1e-3
    gamma: float = 0.99
    polyak: float = 0.005
    expl_noise: float = 0.1             # fractions of the action bound
    policy_noise: float = 0.2
    noise_clip: float = 0.5
    policy_delay: int = 2
    hidden: int = 256
    refresh_steps: tuple = ()           # case refresh for prototype actors
    refresh_window: int = 20_000
    eval_every: int = 20_000
    actor_freeze_steps: int = 0         # fine-tuning: train only the critic until this many transitions


class Critic(nn.Module):
    def __init__(self, d: int, A: int, hidden: int):
        super().__init__()
        mk = lambda: nn.Sequential(nn.Linear(d + A, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.q1, self.q2 = mk(), mk()

    def forward(self, o, a):
        x = torch.cat([o, a], -1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)


class MLPPolicy(nn.Module):
    """Black-box actor: a network on the observation."""

    def __init__(self, d: int, A: int, a_max: float, hidden: int = 256, mean=None, std=None):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, A))
        self.register_buffer("mean", torch.as_tensor(np.zeros(d) if mean is None else mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(np.ones(d) if std is None else std, dtype=torch.float32))
        self.a_max = float(a_max)

    def forward(self, o):
        return self.a_max * torch.tanh(self.net((o - self.mean) / self.std))


class CasePolicy(nn.Module):
    """One library of real cases on the observation (scalar action): a = sum_k softmax_k(-||o - o_k||^2 / tau) u_k."""

    def __init__(self, cases: np.ndarray, a_max: float, tau: float = 0.25, mean=None, std=None, init_actions=None):
        super().__init__()
        from ..actors.torch_prototypes import TorchPrototypeActor
        self.lib = TorchPrototypeActor(np.asarray(cases, dtype=float)[None], tau=tau, a_max=a_max, mean=mean, std=std,
                                       init_actions=None if init_actions is None else np.asarray(init_actions)[None])
        self.a_max, self.tau = float(a_max), float(tau)

    def forward(self, o):
        return self.lib(o, torch.ones(len(o), 1, dtype=o.dtype, device=o.device))[:, None]

    def rebuilt(self, cases: np.ndarray) -> "CasePolicy":
        """A copy with new cases, initialised with this policy's actions there (the policy is kept)."""
        with torch.no_grad():
            init = self(torch.as_tensor(cases, dtype=torch.float32))[:, 0].numpy()
        return CasePolicy(cases, self.a_max, self.tau, self.lib.mean.numpy(), self.lib.std.numpy(), init)


class ProjectedCasePolicy(nn.Module):
    """Cases compared in a learned projection (as ProtoHedge): w_k(o) = softmax_k(-||phi(o) - phi(o_k)||^2 / tau),
    a = sum_k w_k(o) u_k. The cases stay real observations and every action is still an exact sum of case actions;
    only the similarity is learned."""

    def __init__(self, cases: np.ndarray, a_max: float, tau: float = 1.0, mean=None, std=None, init_actions=None,
                 latent: int = 32, hidden: int = 64, proj_state=None, A: int = 1):
        super().__init__()
        cases = np.asarray(cases, dtype=float)
        self.A = int(A)
        d = cases.shape[1]
        self.register_buffer("cases", torch.as_tensor(cases, dtype=torch.float32))
        self.register_buffer("mean", torch.as_tensor(np.zeros(d) if mean is None else mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(np.ones(d) if std is None else std, dtype=torch.float32))
        self.proj = nn.Sequential(nn.Linear(d, hidden), nn.Tanh(), nn.Linear(hidden, latent))
        if proj_state is not None:
            self.proj.load_state_dict(proj_state)
        self.a_max, self.tau, self.latent, self.hidden = float(a_max), float(tau), latent, hidden
        init = np.zeros((len(cases), self.A)) if init_actions is None else \
            np.clip(np.asarray(init_actions, dtype=float).reshape(len(cases), self.A) / a_max, -0.995, 0.995)
        self.theta = nn.Parameter(torch.as_tensor(np.arctanh(init), dtype=torch.float32))      # (K, A)

    def weights(self, o):
        z = self.proj((o - self.mean) / self.std)
        zc = self.proj((self.cases - self.mean) / self.std)
        return torch.softmax(-((z[:, None, :] - zc[None]) ** 2).sum(-1) / self.tau, dim=-1)

    def forward(self, o):
        return self.weights(o) @ (self.a_max * torch.tanh(self.theta))                         # (n, A)

    def rebuilt(self, cases: np.ndarray) -> "ProjectedCasePolicy":
        with torch.no_grad():
            init = self(torch.as_tensor(cases, dtype=torch.float32)).numpy()
        return ProjectedCasePolicy(cases, self.a_max, self.tau, self.mean.numpy(), self.std.numpy(), init,
                                   self.latent, self.hidden, proj_state=self.proj.state_dict(), A=self.A)


def train_td3_vec(reset, observe, step, make_actor, A: int, a_max: float, cfg: VecTD3Config, seed: int,
                  eval_fn=None, log=None):
    """Returns (actor, history). `make_actor(obs_sample)` builds the actor from warm-up observations. The networks
    train on utils.device.train_device() (the CPU unless PROTORL_DEVICE says otherwise); the actor is returned on the
    CPU."""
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
    critic = critic_t = opt_a = opt_c = actor_t = None
    refresh = sorted(cfg.refresh_steps)
    n_up = 0
    while ptr + n <= cap:
        if ptr < cfg.warmup or actor is None:
            a = rng.uniform(-a_max, a_max, (n, A))
        else:
            with torch.no_grad():
                a = actor(torch.as_tensor(obs, dtype=torch.float32, device=dev)).cpu().numpy()
            a = np.clip(a + rng.normal(0, cfg.expl_noise * a_max, a.shape), -a_max, a_max)
        state, cost = step(state, a, rng)
        obs2 = observe(state)
        O[ptr:ptr + n], Aa[ptr:ptr + n], C[ptr:ptr + n], O2[ptr:ptr + n] = obs, a, cost, obs2
        ptr += n
        t_ep += 1
        obs = obs2
        if t_ep == cfg.horizon:                                    # new episodes (time limit, not terminal)
            state, t_ep = reset(n, rng), 0
            obs = observe(state)
        if actor is None and ptr >= cfg.warmup:
            actor = make_actor(O[:ptr]).to(dev)
            actor_t = copy.deepcopy(actor)
            critic = Critic(d, A, cfg.hidden).to(dev)
            critic_t = copy.deepcopy(critic)
            opt_a = torch.optim.Adam(actor.parameters(), lr=cfg.lr_actor)
            opt_c = torch.optim.Adam(critic.parameters(), lr=cfg.lr_critic)
        if actor is None:
            continue
        if refresh and ptr >= refresh[0] and (isinstance(actor, (CasePolicy, ProjectedCasePolicy)) or hasattr(actor, "refresh_cases")):
            refresh.pop(0)
            from ..actors import extract_medoids
            recent = O[max(0, ptr - cfg.refresh_window):ptr].astype(float)
            actor = actor.cpu()                                     # rebuilding reads the cases as arrays
            if hasattr(actor, "refresh_cases"):                     # several libraries, each refreshed on its own data
                actor = actor.refresh_cases(recent, seed + ptr, extract_medoids)
            else:
                z = (recent - recent.mean(0)) / (recent.std(0) + 1e-8)
                K = actor.lib.states.shape[1] if isinstance(actor, CasePolicy) else len(actor.cases)
                actor = actor.rebuilt(recent[extract_medoids(z, K, seed=seed + ptr)])
            actor = actor.to(dev)
            actor_t = copy.deepcopy(actor)
            opt_a = torch.optim.Adam(actor.parameters(), lr=cfg.lr_actor)
        for _ in range(n):                                         # one update per transition
            idx = rng.integers(0, ptr, cfg.batch)
            o, aa = torch.as_tensor(O[idx], device=dev), torch.as_tensor(Aa[idx], device=dev)
            r, o2 = -torch.as_tensor(C[idx], device=dev), torch.as_tensor(O2[idx], device=dev)
            with torch.no_grad():
                noise = (torch.randn_like(aa) * cfg.policy_noise * a_max).clamp(-cfg.noise_clip * a_max, cfg.noise_clip * a_max)
                a2 = (actor_t(o2) + noise).clamp(-a_max, a_max)
                q1t, q2t = critic_t(o2, a2)
                y = r + cfg.gamma * torch.minimum(q1t, q2t)
            q1, q2 = critic(o, aa)
            loss_c = ((q1 - y) ** 2).mean() + ((q2 - y) ** 2).mean()
            opt_c.zero_grad(); loss_c.backward(); opt_c.step()
            n_up += 1
            if n_up % cfg.policy_delay == 0 and ptr >= cfg.actor_freeze_steps:
                loss_a = -critic(o, actor(o))[0].mean()
                opt_a.zero_grad(); loss_a.backward(); opt_a.step()
                with torch.no_grad():
                    for net, tgt in ((actor, actor_t), (critic, critic_t)):
                        soft_update(net, tgt, cfg.polyak, dev)
        if eval_fn is not None and ptr % cfg.eval_every < n:
            val = float(eval_fn(cpu_copy(actor, dev)))
            hist.append({"steps": ptr, "eval": val, "secs": time.time() - t0})
            if log:
                log(f"    step {ptr:7d}  eval {val:.2f}  ({time.time() - t0:.0f}s)")
    return actor.cpu(), {"history": hist, "secs": time.time() - t0, "updates": n_up}
