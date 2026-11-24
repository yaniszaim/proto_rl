"""Recurrent TD3 for vectorised environments: the history-based (RL^2-style) baseline of stage X benchmarks.

The agent sees, at each step, an input x_t (the observation plus whatever raw signals the environment exposes, e.g. the
previous velocity and direction signal) and its own previous action. A GRU summarises the history; actor and critic
have separate GRUs (Ni, Eysenbach and Salakhutdinov, 2022: recurrent model-free RL is a strong baseline for POMDPs and
meta-RL). There is no belief and no knowledge of the observation model: the agent must infer the regime itself.

Training follows TD3 on sequences: the replay buffer keeps whole episodes; each update samples `batch_seqs` windows of
`seq_len` steps, warms the GRU state up over the preceding `burn_in` steps without gradients (R2D2), and applies the TD3
losses on the window. Time-limit ends are not terminal. The environment interface is that of td3_vec:
    reset(n, rng) -> state,     observe(state) -> x (n, d),     step(state, action, rng) -> (state, cost (n,)).
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from ..utils.device import cpu_copy, soft_update, train_device


@dataclass
class RecTD3Config:
    total_steps: int = 600_000          # environment transitions, summed over parallel episodes
    n_env: int = 8
    horizon: int = 1000
    warmup: int = 10_000
    seq_len: int = 64
    burn_in: int = 64
    batch_seqs: int = 32                # 32 windows x 64 steps = 2,048 transitions per update
    updates_per_step: int = 1           # updates per vector step (n_env transitions)
    lr_actor: float = 3e-4
    lr_critic: float = 3e-4
    gamma: float = 0.99
    polyak: float = 0.005
    expl_noise: float = 0.1
    policy_noise: float = 0.2
    noise_clip: float = 0.5
    policy_delay: int = 2
    hidden: int = 256
    rnn_hidden: int = 128
    eval_every: int = 100_000


class Encoder(nn.Module):
    """GRU over u_t = [normalised x_t, previous action]."""

    def __init__(self, d: int, A: int, rnn_hidden: int, mean, std):
        super().__init__()
        self.gru = nn.GRU(d + A, rnn_hidden, batch_first=True)
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32))
        self.d, self.A = d, A

    def inputs(self, x, a_prev):
        return torch.cat([(x - self.mean) / self.std, a_prev], -1)

    def forward(self, x, a_prev, h0=None):
        """x (B, T, d), a_prev (B, T, A) -> states (B, T, H) after each step."""
        out, _ = self.gru(self.inputs(x, a_prev), h0)
        return out

    def warm(self, x, a_prev, lengths):
        """Final state after `lengths[i]` left-aligned steps (zero state where the length is 0)."""
        B = x.shape[0]
        if int(lengths.max()) == 0:
            return torch.zeros(1, B, self.gru.hidden_size, device=x.device)
        packed = pack_padded_sequence(self.inputs(x, a_prev), lengths.clamp(min=1).cpu(), batch_first=True,
                                      enforce_sorted=False)
        _, h = self.gru(packed)
        return h * (lengths > 0).float()[None, :, None]


class RecActor(nn.Module):
    def __init__(self, d: int, A: int, a_max: float, hidden: int, rnn_hidden: int, mean, std):
        super().__init__()
        self.enc = Encoder(d, A, rnn_hidden, mean, std)
        self.head = nn.Sequential(nn.Linear(rnn_hidden + d, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                  nn.Linear(hidden, A))
        self.a_max, self.A = float(a_max), A

    def act(self, H, x):
        return self.a_max * torch.tanh(self.head(torch.cat([H, (x - self.enc.mean) / self.enc.std], -1)))

    def step(self, x, a_prev, h):
        """One step for n parallel episodes: x (n, d), a_prev (n, A), h (1, n, H) -> (action (n, A), h)."""
        out, h = self.enc.gru(self.enc.inputs(x, a_prev)[:, None], h)
        return self.act(out[:, 0], x), h


class RecCritic(nn.Module):
    def __init__(self, d: int, A: int, hidden: int, rnn_hidden: int, mean, std):
        super().__init__()
        self.enc = Encoder(d, A, rnn_hidden, mean, std)
        mk = lambda: nn.Sequential(nn.Linear(rnn_hidden + d + A, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                   nn.Linear(hidden, 1))
        self.q1, self.q2 = mk(), mk()

    def q(self, H, x, a):
        z = torch.cat([H, (x - self.enc.mean) / self.enc.std, a], -1)
        return self.q1(z).squeeze(-1), self.q2(z).squeeze(-1)


class Replay:
    """Whole episodes of n_env parallel environments: x has one more step than actions and costs."""

    def __init__(self, n_episodes: int, horizon: int, d: int, A: int):
        self.X = np.zeros((n_episodes, horizon + 1, d), np.float32)
        self.Aa = np.zeros((n_episodes, horizon, A), np.float32)
        self.C = np.zeros((n_episodes, horizon), np.float32)
        self.len = np.zeros(n_episodes, np.int64)          # transitions stored per episode
        self.horizon, self.n_ep = horizon, 0

    def sample(self, rng, B: int, L: int, K: int, device=None):
        """Windows [s, s+L) with burn-in [s-K, s) clipped at the episode start. Returns tensors (on `device`; the
        default leaves them on the CPU, as before)."""
        ok = np.flatnonzero(self.len >= L)
        e = ok[rng.integers(0, len(ok), B)]
        s = rng.integers(0, self.len[e] - L + 1)
        b0 = np.maximum(0, s - K)
        lengths = s - b0
        d, A = self.X.shape[2], self.Aa.shape[2]
        Xb, Ab = np.zeros((B, K, d), np.float32), np.zeros((B, K, A), np.float32)
        Xm, Ap, Am, Cm = (np.zeros((B, L + 1, d), np.float32), np.zeros((B, L + 1, A), np.float32),
                          np.zeros((B, L, A), np.float32), np.zeros((B, L), np.float32))
        for i in range(B):
            ei, si, bi, li = e[i], s[i], b0[i], lengths[i]
            if li:
                Xb[i, :li] = self.X[ei, bi:si]
                Ab[i, :li] = self.prev_actions(ei, bi, si)
            Xm[i] = self.X[ei, si:si + L + 1]
            Ap[i] = self.prev_actions(ei, si, si + L + 1)
            Am[i] = self.Aa[ei, si:si + L]
            Cm[i] = self.C[ei, si:si + L]
        T = lambda z: torch.as_tensor(z, device=device)
        return T(Xb), T(Ab), torch.as_tensor(lengths, device=device), T(Xm), T(Ap), T(Am), T(Cm)

    def prev_actions(self, e: int, a: int, b: int):
        """a_{t-1} for t in [a, b), zero at t = 0."""
        out = np.zeros((b - a, self.Aa.shape[2]), np.float32)
        lo = max(a, 1)
        if b > lo:
            out[lo - a:] = self.Aa[e, lo - 1:b - 1]
        return out


def states(enc: Encoder, Xb, Ab, lengths, Xm, Ap):
    """GRU states over the window, after a gradient-free burn-in."""
    with torch.no_grad():
        h0 = enc.warm(Xb, Ab, lengths)
    return enc(Xm, Ap, h0)


def train_rtd3(reset, observe, step, A: int, a_max: float, cfg: RecTD3Config, seed: int, eval_fn=None, log=None):
    """Returns (actor, info). The actor is a RecActor; use RecActor.step for rollouts. The networks train on
    utils.device.train_device(); the actor is returned on the CPU."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    dev = train_device()
    n, H = cfg.n_env, cfg.horizon
    state = reset(n, rng)
    x = observe(state)
    d = x.shape[1]
    buf = Replay(cfg.total_steps // H + n, H, d, A)
    actor = critic = actor_t = critic_t = opt_a = opt_c = None
    h = None
    a_prev = np.zeros((n, A), np.float32)
    ep = np.arange(n)                                       # buffer rows of the running episodes
    buf.n_ep = n
    buf.X[ep, 0] = x
    steps, t_ep, n_up, hist, t0 = 0, 0, 0, [], time.time()
    while steps + n <= cfg.total_steps:
        if actor is None:
            a = rng.uniform(-a_max, a_max, (n, A))
        else:
            with torch.no_grad():
                at, h = actor.step(torch.as_tensor(x, dtype=torch.float32, device=dev),
                                   torch.as_tensor(a_prev, device=dev), h)
            a = np.clip(at.cpu().numpy() + rng.normal(0, cfg.expl_noise * a_max, (n, A)), -a_max, a_max)
        state, cost = step(state, a, rng)
        x = observe(state)
        buf.Aa[ep, t_ep], buf.C[ep, t_ep], buf.X[ep, t_ep + 1] = a, cost, x
        t_ep += 1
        buf.len[ep] = t_ep
        steps += n
        a_prev = a.astype(np.float32)
        if t_ep == H:                                        # new episodes (time limit, not terminal)
            state, t_ep = reset(n, rng), 0
            x = observe(state)
            ep = np.arange(buf.n_ep, buf.n_ep + n)
            buf.n_ep += n
            buf.X[ep, 0] = x
            a_prev[:] = 0.0
            h = None
        if actor is None and steps >= cfg.warmup:
            m = buf.X[:buf.n_ep].reshape(-1, d)
            m = m[np.abs(m).sum(1) > 0]
            mean, std = m.mean(0), m.std(0) + 1e-6
            actor = RecActor(d, A, a_max, cfg.hidden, cfg.rnn_hidden, mean, std).to(dev)
            critic = RecCritic(d, A, cfg.hidden, cfg.rnn_hidden, mean, std).to(dev)
            actor_t, critic_t = copy.deepcopy(actor), copy.deepcopy(critic)
            opt_a = torch.optim.Adam(actor.parameters(), lr=cfg.lr_actor)
            opt_c = torch.optim.Adam(critic.parameters(), lr=cfg.lr_critic)
            h = None                                         # running episodes continue with a fresh state
        if actor is None:
            continue
        for _ in range(cfg.updates_per_step):
            Xb, Ab, lens, Xm, Ap, Am, Cm = buf.sample(rng, cfg.batch_seqs, cfg.seq_len, cfg.burn_in, device=dev)
            with torch.no_grad():
                Ht = states(critic_t.enc, Xb, Ab, lens, Xm, Ap)            # (B, L+1, H)
                Hat = states(actor_t.enc, Xb, Ab, lens, Xm, Ap)
                a2 = actor_t.act(Hat[:, 1:], Xm[:, 1:])
                noise = (torch.randn_like(a2) * cfg.policy_noise * a_max).clamp(-cfg.noise_clip * a_max, cfg.noise_clip * a_max)
                a2 = (a2 + noise).clamp(-a_max, a_max)
                q1t, q2t = critic_t.q(Ht[:, 1:], Xm[:, 1:], a2)
                y = -Cm + cfg.gamma * torch.minimum(q1t, q2t)
            Hc = states(critic.enc, Xb, Ab, lens, Xm, Ap)
            q1, q2 = critic.q(Hc[:, :-1], Xm[:, :-1], Am)
            loss_c = ((q1 - y) ** 2).mean() + ((q2 - y) ** 2).mean()
            opt_c.zero_grad(); loss_c.backward(); opt_c.step()
            n_up += 1
            if n_up % cfg.policy_delay == 0:
                Ha = states(actor.enc, Xb, Ab, lens, Xm, Ap)
                loss_a = -critic.q(Hc[:, :-1].detach(), Xm[:, :-1], actor.act(Ha[:, :-1], Xm[:, :-1]))[0].mean()
                opt_a.zero_grad(); loss_a.backward(); opt_a.step()
                with torch.no_grad():
                    for net, tgt in ((actor, actor_t), (critic, critic_t)):
                        soft_update(net, tgt, cfg.polyak, dev)
        if eval_fn is not None and steps % cfg.eval_every < n:
            val = float(eval_fn(cpu_copy(actor, dev)))
            hist.append({"steps": steps, "eval": val, "secs": time.time() - t0})
            if log:
                log(f"    step {steps:7d}  eval {val:.2f}  ({time.time() - t0:.0f}s)")
    return actor.cpu(), {"history": hist, "secs": time.time() - t0, "updates": n_up}
