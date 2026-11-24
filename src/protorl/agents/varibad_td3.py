"""VariBAD-style belief agent with an off-policy TD3 controller (stage X baselines).

VariBAD (Zintgraf et al., 2020) learns its own belief: a GRU encoder maps the history to a Gaussian posterior
q(m | history) over a task latent m, trained as a VAE whose decoder predicts rewards from (state, action, m); the
policy acts on (state, posterior mean, posterior log-variance), and RL gradients do not reach the encoder. As in BOReL
(Dorfman et al., 2021) the controller here is off-policy (TD3, sharing td3_vec's settings), and the posterior of every
replayed step is recomputed with the current encoder (sequence replay with burn-in, as in rtd3).

The regime switches within the episode, so decoding the whole episode from one latent (VariBAD's ELBO) is misspecified.
The decoder therefore reconstructs only the transitions within +-`window` steps of each time step, and the KL term is
taken to the previous step's posterior (VariBAD's prior), which lets the latent move after a switch.

Inputs per step: x_t = [observation (n_obs), previous velocity, previous signal] and the previous action. The decoder
predicts the signal y_i (normalised) from (observation_i, action_i, velocity_i, m).
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from ..utils.device import cpu_copy, soft_update, train_device
from .rtd3 import Encoder, Replay


@dataclass
class VariBADConfig:
    total_steps: int = 600_000
    n_env: int = 8
    horizon: int = 1000
    warmup: int = 10_000
    seq_len: int = 64
    burn_in: int = 64
    batch_seqs: int = 32
    updates_per_step: int = 1
    lr_actor: float = 3e-4
    lr_critic: float = 3e-4
    lr_vae: float = 1e-3
    gamma: float = 0.99
    polyak: float = 0.005
    expl_noise: float = 0.1
    policy_noise: float = 0.2
    noise_clip: float = 0.5
    policy_delay: int = 2
    hidden: int = 256
    rnn_hidden: int = 128
    latent: int = 5                    # VariBAD's latent size for the MuJoCo direction tasks
    window: int = 16                   # decode transitions within +-window steps of each posterior
    kl_weight: float = 1.0
    dec_hidden: int = 64
    eval_every: int = 100_000


class BeliefEncoder(nn.Module):
    """GRU (rtd3.Encoder) followed by a linear map to the posterior's mean and log-variance."""

    def __init__(self, d: int, A: int, rnn_hidden: int, latent: int, mean, std):
        super().__init__()
        self.enc = Encoder(d, A, rnn_hidden, mean, std)
        self.head = nn.Linear(rnn_hidden, 2 * latent)
        self.latent = latent

    def posterior(self, H):
        mu, logvar = self.head(H).chunk(2, -1)
        return mu, logvar.clamp(-10.0, 4.0)

    def window(self, Xb, Ab, lengths, Xm, Ap):
        """Posteriors before the window (from the burn-in state) and after each window step."""
        with torch.no_grad():
            h0 = self.enc.warm(Xb, Ab, lengths)                                         # (1, B, H)
        H = self.enc(Xm, Ap, h0)                                                        # (B, L+1, H)
        mu0, lv0 = self.posterior(h0[0])
        prior_mu = torch.where(lengths[:, None] > 0, mu0, torch.zeros_like(mu0))        # episode start: N(0, I)
        prior_lv = torch.where(lengths[:, None] > 0, lv0, torch.zeros_like(lv0))
        mu, lv = self.posterior(H)
        return mu, lv, prior_mu, prior_lv


class VariBADActor(nn.Module):
    def __init__(self, belief: BeliefEncoder, n_obs: int, A: int, a_max: float, hidden: int):
        super().__init__()
        self.belief = belief
        self.n_obs, self.A, self.a_max = n_obs, A, float(a_max)
        self.head = nn.Sequential(nn.Linear(n_obs + 2 * belief.latent, hidden), nn.ReLU(), nn.Linear(hidden, hidden),
                                  nn.ReLU(), nn.Linear(hidden, A))

    def obs_part(self, x):
        enc = self.belief.enc
        return ((x - enc.mean) / enc.std)[..., :self.n_obs]

    def act(self, x, mu, lv):
        return self.a_max * torch.tanh(self.head(torch.cat([self.obs_part(x), mu, lv], -1)))

    def step(self, x, a_prev, h):
        """One step for n parallel episodes (the interface of rtd3.RecActor)."""
        enc = self.belief.enc
        out, h = enc.gru(enc.inputs(x, a_prev)[:, None], h)
        mu, lv = self.belief.posterior(out[:, 0])
        return self.act(x, mu, lv), h


class BeliefCritic(nn.Module):
    def __init__(self, n_obs: int, latent: int, A: int, hidden: int):
        super().__init__()
        mk = lambda: nn.Sequential(nn.Linear(n_obs + 2 * latent + A, hidden), nn.ReLU(), nn.Linear(hidden, hidden),
                                   nn.ReLU(), nn.Linear(hidden, 1))
        self.q1, self.q2 = mk(), mk()

    def forward(self, o, mu, lv, a):
        z = torch.cat([o, mu, lv, a], -1)
        return self.q1(z).squeeze(-1), self.q2(z).squeeze(-1)


def gauss_kl(mu, lv, mu_p, lv_p):
    """KL(N(mu, e^lv) || N(mu_p, e^lv_p)), summed over the latent."""
    return 0.5 * (lv_p - lv + (lv.exp() + (mu - mu_p) ** 2) / lv_p.exp() - 1.0).sum(-1)


def train_varibad_td3(reset, observe, step, A: int, a_max: float, cfg: VariBADConfig, seed: int, n_obs: int,
                      eval_fn=None, log=None, n_vel: int = 1):
    """x columns: [observation (n_obs), previous velocity (n_vel: 1 on HalfCheetah, 2 on Ant), previous signal].
    Returns (actor, info). The networks train on utils.device.train_device(); the actor is returned on the CPU."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    dev = train_device()
    n, H = cfg.n_env, cfg.horizon
    state = reset(n, rng)
    x = observe(state)
    d = x.shape[1]
    buf = Replay(cfg.total_steps // H + n, H, d, A)
    actor = actor_t = critic = critic_t = decoder = opt_a = opt_c = opt_v = None
    y_mean = y_std = None
    h = None
    a_prev = np.zeros((n, A), np.float32)
    ep = np.arange(n)
    buf.n_ep = n
    buf.X[ep, 0] = x
    steps, t_ep, n_up, hist, t0 = 0, 0, 0, [], time.time()
    L, k = cfg.seq_len, cfg.window
    idx = torch.arange(L)
    band = ((idx[:, None] - idx[None]).abs() <= k).float().to(dev)                      # (t, i) pairs decoded
    vae_log = []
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
        if t_ep == H:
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
            y_mean, y_std = float(mean[-1]), float(std[-1])
            belief = BeliefEncoder(d, A, cfg.rnn_hidden, cfg.latent, mean, std)
            actor = VariBADActor(belief, n_obs, A, a_max, cfg.hidden)
            critic = BeliefCritic(n_obs, cfg.latent, A, cfg.hidden)
            decoder = nn.Sequential(nn.Linear(n_obs + A + n_vel + cfg.latent, cfg.dec_hidden), nn.ReLU(),
                                    nn.Linear(cfg.dec_hidden, cfg.dec_hidden), nn.ReLU(), nn.Linear(cfg.dec_hidden, 1))
            actor, critic, decoder = actor.to(dev), critic.to(dev), decoder.to(dev)     # belief moves with the actor
            actor_t, critic_t = copy.deepcopy(actor), copy.deepcopy(critic)
            opt_a = torch.optim.Adam(actor.head.parameters(), lr=cfg.lr_actor)
            opt_c = torch.optim.Adam(critic.parameters(), lr=cfg.lr_critic)
            opt_v = torch.optim.Adam(list(belief.parameters()) + list(decoder.parameters()), lr=cfg.lr_vae)
            h = None
        if actor is None:
            continue
        for _ in range(cfg.updates_per_step):
            Xb, Ab, lens, Xm, Ap, Am, Cm = buf.sample(rng, cfg.batch_seqs, L, cfg.burn_in, device=dev)
            B = Xm.shape[0]
            # --- VAE: posterior after each step t decodes the signals of transitions i with |i - t| <= window
            mu, lv, mu_p, lv_p = actor.belief.window(Xb, Ab, lens, Xm, Ap)              # (B, L+1, latent)
            mz = mu[:, :L] + torch.randn_like(mu[:, :L]) * (0.5 * lv[:, :L]).exp()      # samples for t in [s, s+L)
            o_i = actor.obs_part(Xm[:, :L])                                             # transitions i in [s, s+L)
            enc_ = actor.belief.enc
            v_i = (Xm[:, 1:, -1 - n_vel:-1] - enc_.mean[-1 - n_vel:-1]) / enc_.std[-1 - n_vel:-1]   # (B, L, n_vel)
            y_i = (Xm[:, 1:, -1] - y_mean) / y_std                                      # (B, L)
            inp = torch.cat([o_i, Am, v_i], -1)                                         # (B, L, n_obs + A + n_vel)
            pair = torch.cat([inp[:, None].expand(B, L, L, inp.shape[-1]), mz[:, :, None].expand(B, L, L, cfg.latent)], -1)
            pred = decoder(pair).squeeze(-1)                                            # (B, t, i)
            rec = (0.5 * (pred - y_i[:, None]) ** 2 * band).sum(-1)                     # (B, t)
            prev_mu = torch.cat([mu_p[:, None], mu[:, :L - 1]], 1)
            prev_lv = torch.cat([lv_p[:, None], lv[:, :L - 1]], 1)
            kl = gauss_kl(mu[:, :L], lv[:, :L], prev_mu, prev_lv)                       # (B, t)
            loss_v = (rec + cfg.kl_weight * kl).mean()
            opt_v.zero_grad(); loss_v.backward(); opt_v.step()
            # --- TD3 on (observation, posterior), posteriors detached (no RL gradient into the encoder)
            mu_d, lv_d = mu.detach(), lv.detach()
            o_all = actor.obs_part(Xm)
            with torch.no_grad():
                a2 = actor_t.act(Xm[:, 1:], mu_d[:, 1:], lv_d[:, 1:])
                noise = (torch.randn_like(a2) * cfg.policy_noise * a_max).clamp(-cfg.noise_clip * a_max, cfg.noise_clip * a_max)
                a2 = (a2 + noise).clamp(-a_max, a_max)
                q1t, q2t = critic_t(o_all[:, 1:], mu_d[:, 1:], lv_d[:, 1:], a2)
                y = -Cm + cfg.gamma * torch.minimum(q1t, q2t)
            q1, q2 = critic(o_all[:, :-1], mu_d[:, :-1], lv_d[:, :-1], Am)
            loss_c = ((q1 - y) ** 2).mean() + ((q2 - y) ** 2).mean()
            opt_c.zero_grad(); loss_c.backward(); opt_c.step()
            n_up += 1
            if n_up % cfg.policy_delay == 0:
                loss_a = -critic(o_all[:, :-1], mu_d[:, :-1], lv_d[:, :-1], actor.act(Xm[:, :-1], mu_d[:, :-1], lv_d[:, :-1]))[0].mean()
                opt_a.zero_grad(); loss_a.backward(); opt_a.step()
                with torch.no_grad():
                    for net, tgt in ((actor, actor_t), (critic, critic_t)):
                        soft_update(net, tgt, cfg.polyak, dev)
            if n_up % 1000 == 0:
                vae_log.append({"updates": n_up, "rec": float(rec.mean() / band.sum(-1).mean()), "kl": float(kl.mean())})
        if eval_fn is not None and steps % cfg.eval_every < n:
            val = float(eval_fn(cpu_copy(actor, dev)))
            hist.append({"steps": steps, "eval": val, "secs": time.time() - t0})
            if log:
                log(f"    step {steps:7d}  eval {val:.2f}  ({time.time() - t0:.0f}s)")
    return actor.cpu(), {"history": hist, "secs": time.time() - t0, "updates": n_up, "vae": vae_log}
