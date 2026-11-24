"""VariBAD (Zintgraf et al., ICLR 2020), reimplemented from the authors' code (github.com/lmzintgraf/varibad, MIT;
read for this, never run) with their MuJoCo settings (config/mujoco/args_cheetah_dir_varibad.py, args_ant_dir_*):

  encoder  action (16), state (32) and reward (16) embeddings with ReLU -> GRU (128, orthogonal weights, zero biases)
           -> mean and log-variance of a 5-dim latent; the prior is the output at a zero hidden state; the hidden
           state resets when the task does
  decoder  reward from (latent, next-state embedding, action embedding, previous-state embedding) -> [64, 32] ReLU ->
           1, squared error
  ELBO     50 sampled latents of a trajectory (the prior included) each reconstruct 50 sampled rewards from anywhere
           in it (past and future); KL of each posterior to the previous one (the first to N(0, I)); reconstruction
           summed over ELBO and decode terms and averaged over trajectories, KL summed (as the official code does);
           kl_weight 0.1; Adam 1e-3; one update per policy update on 10 trajectories; truncated BPTT every 50 steps;
           gradient norms 1.0; starts after 5,000 frames
  policy   PPO on [state normalised -> 64 tanh, (latent mean, log-variance) normalised -> 64 tanh] -> separate
           [128, 128] tanh actor and critic (normc initialisation); Gaussian actions, a learned state-independent std
           (initially 1), mean through tanh on HalfCheetah (not on Ant); clip 0.1, Huber clipped value loss
           (coefficient 0.5), entropy 0.01, lr 7e-4, gamma 0.97, GAE 0.9, gradient norm 0.5, rewards scaled by a
           running std of the discounted return (clipped at 10), proper time limits; old log-probabilities recomputed
           after the normalisation update; HalfCheetah 16 epochs x 4 minibatches of 16 x 800 steps, Ant 2 x 1 of 16 x 200
Differences that our tasks force, stated:
  * the encoder's reward input and the decoder's target are the signal the agent observes (our worlds show the
    direction only through a noisy signal y; the true reward trains the policy, as in every learner here);
  * the VAE buffer keeps 4M transitions (the official 10,000 trajectories of 400 steps), because our episodes are
    1,000 steps;
  * our worlds switch the task inside the episode, which VariBAD does not model. That is what S2 measures.
Networks train on utils.device.train_device(); the returned agent is on the CPU.
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..utils.device import train_device


@dataclass
class VariBADPPOConfig:
    num_frames: int = 100_000_000
    n_env: int = 16
    num_steps: int = 800
    ppo_epochs: int = 16
    ppo_minibatch: int = 4
    clip: float = 0.1
    lr_policy: float = 7e-4
    eps: float = 1e-8
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    gamma: float = 0.97
    gae_lambda: float = 0.9
    max_grad_norm: float = 0.5
    init_std: float = 1.0
    tanh_mean: bool = True
    policy_layers: tuple = (128, 128)
    policy_state_embed: int = 64
    policy_latent_embed: int = 64
    norm_rew: bool = True
    rew_clip: float = 10.0
    lr_vae: float = 1e-3
    vae_buffer_transitions: int = 4_000_000
    precollect: int = 5000
    vae_batch_trajs: int = 10
    tbptt: int = 50
    subsample_elbos: int = 50
    subsample_decodes: int = 50
    vae_updates: int = 1
    kl_weight: float = 0.1
    action_embed: int = 16
    state_embed: int = 32
    reward_embed: int = 16
    gru_hidden: int = 128
    latent_dim: int = 5
    decoder_layers: tuple = (64, 32)
    encoder_grad_norm: float = 1.0
    decoder_grad_norm: float = 1.0
    task_input: bool = False          # the expert: the true task replaces the latent; no VAE


# official settings per robot (only the differences from the HalfCheetah defaults)
OFFICIAL = {"cheetah": {}, "ant": {"tanh_mean": False, "ppo_epochs": 2, "ppo_minibatch": 1, "num_steps": 200}}


class RunningMeanStd(nn.Module):
    """Running mean and variance (the parallel update of the official helpers), kept as buffers so they move and save
    with the network."""

    def __init__(self, shape):
        super().__init__()
        self.register_buffer("mean", torch.zeros(shape))
        self.register_buffer("var", torch.ones(shape))
        self.register_buffer("count", torch.tensor(1e-4))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        x = x.reshape(-1, *self.mean.shape)
        bm, bv, bc = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        delta, tot = bm - self.mean, self.count + bc
        m2 = self.var * self.count + bv * bc + delta ** 2 * self.count * bc / tot
        self.mean.copy_(self.mean + delta * bc / tot)
        self.var.copy_(m2 / tot)
        self.count.copy_(tot)

    def norm(self, x):
        return (x - self.mean) / torch.sqrt(self.var + 1e-8)


def normc_(w: torch.Tensor, gain: float = 1.0) -> None:
    with torch.no_grad():
        w.normal_(0, 1)
        w *= gain / torch.sqrt(w.pow(2).sum(1, keepdim=True))


def lin(i, o, gain=None):
    m = nn.Linear(i, o)
    if gain is not None:
        normc_(m.weight, gain)
        nn.init.constant_(m.bias, 0.0)
    return m


class Encoder(nn.Module):
    def __init__(self, obs_dim, act_dim, cfg: VariBADPPOConfig):
        super().__init__()
        self.fa, self.fs, self.fr = nn.Linear(act_dim, cfg.action_embed), nn.Linear(obs_dim, cfg.state_embed), \
            nn.Linear(1, cfg.reward_embed)
        self.gru = nn.GRU(cfg.action_embed + cfg.state_embed + cfg.reward_embed, cfg.gru_hidden)
        for name, p in self.gru.named_parameters():
            nn.init.constant_(p, 0) if "bias" in name else nn.init.orthogonal_(p)
        self.mu, self.logvar = nn.Linear(cfg.gru_hidden, cfg.latent_dim), nn.Linear(cfg.gru_hidden, cfg.latent_dim)
        self.H = cfg.gru_hidden

    def heads(self, h):
        return self.mu(h), self.logvar(h)

    def embed(self, a, s, r):
        return torch.cat([F.relu(self.fa(a)), F.relu(self.fs(s)), F.relu(self.fr(r))], -1)

    def step(self, h, a, s_next, r):
        """One transition for n parallel episodes: h (1, n, H) -> (h', mean, logvar)."""
        out, h = self.gru(self.embed(a, s_next, r)[None], h)
        m, lv = self.heads(out[0])
        return h, m, lv

    def sequence(self, a, s_next, r, tbptt: int):
        """Whole trajectories (L, B, .) -> (means, logvars) of length L + 1 (the prior first)."""
        L, B = a.shape[:2]
        h = torch.zeros(1, B, self.H, device=a.device)
        x = self.embed(a, s_next, r)
        outs = []
        for i in range(0, L, tbptt):
            o, h = self.gru(x[i:i + tbptt], h)
            outs.append(o)
            h = h.detach()
        out = torch.cat([torch.zeros(1, B, self.H, device=a.device), torch.cat(outs)], 0)
        return self.heads(out)


class RewardDecoder(nn.Module):
    def __init__(self, obs_dim, act_dim, cfg: VariBADPPOConfig):
        super().__init__()
        self.fs, self.fa = nn.Linear(obs_dim, cfg.state_embed), nn.Linear(act_dim, cfg.action_embed)
        dims = [cfg.latent_dim + 2 * cfg.state_embed + cfg.action_embed, *cfg.decoder_layers]
        self.layers = nn.ModuleList(nn.Linear(i, o) for i, o in zip(dims[:-1], dims[1:]))
        self.out = nn.Linear(dims[-1], 1)

    def forward(self, z, s_next, s_prev, a):
        h = torch.cat([z, F.relu(self.fs(s_next)), F.relu(self.fa(a)), F.relu(self.fs(s_prev))], -1)
        for layer in self.layers:
            h = F.relu(layer(h))
        return self.out(h)


class Policy(nn.Module):
    def __init__(self, obs_dim, cond_dim, act_dim, cfg: VariBADPPOConfig):
        super().__init__()
        g = nn.init.calculate_gain("tanh")
        self.fs, self.fz = lin(obs_dim, cfg.policy_state_embed), lin(cond_dim, cfg.policy_latent_embed)
        dims = [cfg.policy_state_embed + cfg.policy_latent_embed, *cfg.policy_layers]
        self.actor = nn.ModuleList(lin(i, o, g) for i, o in zip(dims[:-1], dims[1:]))
        self.critic = nn.ModuleList(lin(i, o, g) for i, o in zip(dims[:-1], dims[1:]))
        self.v = nn.Linear(dims[-1], 1)
        self.mean = lin(dims[-1], act_dim, 1.0)
        self.logstd = nn.Parameter(torch.full((act_dim,), math.log(cfg.init_std)))
        self.tanh_mean = cfg.tanh_mean
        self.state_rms, self.cond_rms = RunningMeanStd((obs_dim,)), RunningMeanStd((cond_dim,))

    def forward(self, s, c):
        x = torch.cat([torch.tanh(self.fs(self.state_rms.norm(s))), torch.tanh(self.fz(self.cond_rms.norm(c)))], -1)
        ha, hc = x, x
        for la, lc in zip(self.actor, self.critic):
            ha, hc = torch.tanh(la(ha)), torch.tanh(lc(hc))
        mean = self.mean(ha)
        mean = torch.tanh(mean) if self.tanh_mean else mean
        return self.v(hc)[..., 0], mean, torch.clamp(self.logstd.exp(), min=1e-6)

    def log_prob(self, mean, std, a):
        return (-0.5 * ((a - mean) / std) ** 2 - torch.log(std) - 0.5 * math.log(2 * math.pi)).sum(-1)

    def entropy(self, std):
        return (0.5 + 0.5 * math.log(2 * math.pi) + torch.log(std)).sum(-1)


class VariBADAgent(nn.Module):
    """What a rollout needs: the encoder (absent for the expert) and the policy. act() is deterministic (the mean)."""

    def __init__(self, enc, pol, task_input: bool, latent_dim: int, hidden: int):
        super().__init__()
        self.enc, self.pol, self.task_input, self.latent_dim, self.H = enc, pol, task_input, latent_dim, hidden

    @torch.no_grad()
    def start(self, n: int, dev=None):
        """The prior: a zero hidden state and its latent (no gradient: RL never trains the encoder)."""
        dev = dev or next(self.parameters()).device
        h = torch.zeros(1, n, self.H, device=dev)
        if self.enc is None:
            return h, None
        m, lv = self.enc.heads(h[0])
        return h, torch.cat([m, lv], -1)

    def update(self, h, a, s_next, r):
        h, m, lv = self.enc.step(h, a, s_next, r)
        return h, torch.cat([m, lv], -1)


class VAEBuffer:
    """Whole trajectories (one task each), first in, first out."""

    def __init__(self, cap: int, L: int, obs_dim: int, act_dim: int):
        self.prev = np.zeros((cap, L, obs_dim), np.float32)
        self.next = np.zeros((cap, L, obs_dim), np.float32)
        self.act = np.zeros((cap, L, act_dim), np.float32)
        self.rew = np.zeros((cap, L, 1), np.float32)
        self.cap, self.n, self.ptr = cap, 0, 0

    def add(self, prev, nxt, act, rew):
        for i in range(len(prev)):
            self.prev[self.ptr], self.next[self.ptr], self.act[self.ptr], self.rew[self.ptr] = prev[i], nxt[i], act[i], rew[i]
            self.ptr = (self.ptr + 1) % self.cap
            self.n = min(self.n + 1, self.cap)

    def sample(self, rng, B: int, dev):
        idx = rng.integers(0, self.n, B)
        T = lambda x: torch.as_tensor(x[idx].transpose(1, 0, 2), device=dev)          # (L, B, .)
        return T(self.prev), T(self.next), T(self.act), T(self.rew)


def vae_loss(enc: Encoder, dec: RewardDecoder, prev, nxt, act, rew, cfg: VariBADPPOConfig, gen: torch.Generator):
    """The official ELBO with subsampled latents and decodes (vae.compute_loss, trajectories of equal length)."""
    L, B = act.shape[:2]
    mean, logvar = enc.sequence(act, nxt, rew, cfg.tbptt)                                # (L + 1, B, z)
    z = mean + torch.randn(mean.shape, generator=gen, device=mean.device) * (0.5 * logvar).exp()
    E, D = cfg.subsample_elbos, cfg.subsample_decodes
    ei = torch.randint(0, L + 1, (E, B), generator=gen, device=mean.device)               # latent indices
    bi = torch.arange(B, device=mean.device)
    zs = z[ei, bi[None]]                                                                 # (E, B, z)
    di = torch.randint(0, L, (E, D, B), generator=gen, device=mean.device)               # decoded steps
    pick = lambda x: x[di, bi[None, None]]                                               # (E, D, B, .)
    pred = dec(zs[:, None].expand(E, D, B, zs.shape[-1]), pick(nxt), pick(prev), pick(act))
    rec = ((pred - pick(rew)) ** 2).mean(-1).sum(0).sum(0).mean()
    m_all = torch.cat([torch.zeros_like(mean[:1]), mean])
    lv_all = torch.cat([torch.zeros_like(logvar[:1]), logvar])
    mu, m, logE, logS = m_all[1:], m_all[:-1], lv_all[1:], lv_all[:-1]
    kl = 0.5 * (logS.sum(-1) - logE.sum(-1) - mean.shape[-1] + (logE.exp() / logS.exp()).sum(-1)
                + ((m - mu) ** 2 / logS.exp()).sum(-1))                                  # (L + 1, B)
    kl = kl[ei, bi[None]].sum(0).sum(0)
    return rec + cfg.kl_weight * kl, float(rec.detach()), float(kl.detach())


def train_varibad_ppo(env, cfg: VariBADPPOConfig, seed: int, log=None, eval_fn=None, eval_every: int = 0):
    """env: a vectorised task environment (benchmarks/varibad_tasks.py) with n, obs_dim, act_dim, task_dim, horizon,
    rollouts_per_task, reset_task(rng), reset(rng) -> obs, step(a, rng) -> (obs, reward, signal), task().
    Returns (agent on the CPU, info)."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    dev = train_device()
    try:
        gen = torch.Generator(device=dev).manual_seed(seed)
    except RuntimeError:                                   # a device without its own generator: the global one
        gen = None
    n, d, A = env.n, env.obs_dim, env.act_dim
    assert n == cfg.n_env
    cond = env.task_dim if cfg.task_input else 2 * cfg.latent_dim
    enc = None if cfg.task_input else Encoder(d, A, cfg).to(dev)
    dec = None if cfg.task_input else RewardDecoder(d, A, cfg).to(dev)
    pol = Policy(d, cond, A, cfg).to(dev)
    agent = VariBADAgent(enc, pol, cfg.task_input, cfg.latent_dim, cfg.gru_hidden)
    opt = torch.optim.Adam(pol.parameters(), lr=cfg.lr_policy, eps=cfg.eps)
    opt_v = None if enc is None else torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=cfg.lr_vae)
    L = env.horizon * env.rollouts_per_task
    buf = None if enc is None else VAEBuffer(max(cfg.vae_buffer_transitions // L, cfg.vae_batch_trajs), L, d, A)
    ret_rms = RunningMeanStd(()).to(dev)
    ret = torch.zeros(n, device=dev)
    T = cfg.num_steps
    to = lambda x: torch.as_tensor(np.asarray(x, dtype=np.float32), device=dev)

    env.reset_task(rng)
    obs = to(env.reset(rng))
    h, c = agent.start(n, dev)
    if cfg.task_input:
        c = to(env.task())
    t_roll, k_roll = 0, 0
    traj = {"prev": np.zeros((n, L, d), np.float32), "next": np.zeros((n, L, d), np.float32),
            "act": np.zeros((n, L, A), np.float32), "rew": np.zeros((n, L, 1), np.float32)}
    t_traj = 0
    frames, n_up, hist, t0 = 0, 0, [], time.time()
    vae_log = []
    while frames < cfg.num_frames:
        S, C, Aa, LP, V, Rn, MK, BM = ([] for _ in range(8))
        with torch.no_grad():
            for t in range(T):
                v, mean, std = pol(obs, c)
                a = mean + std * torch.randn(mean.shape, generator=gen, device=dev)
                lp = pol.log_prob(mean, std, a)
                o2, r, sig = env.step(a.cpu().numpy().astype(float), rng)      # the environment clips for physics
                o2, r_t, sig_t = to(o2), to(r), to(sig)[:, None]
                if buf is not None:                                # the raw sampled action, as the official code
                    traj["prev"][:, t_traj], traj["next"][:, t_traj] = obs.cpu().numpy(), o2.cpu().numpy()
                    traj["act"][:, t_traj], traj["rew"][:, t_traj] = a.cpu().numpy(), sig_t.cpu().numpy()
                t_traj += 1
                if enc is not None:
                    h, c_next = agent.update(h, a, o2, sig_t)
                else:
                    c_next = c
                if cfg.norm_rew:                                   # the official VecNormalize on the policy's reward
                    ret = ret * cfg.gamma + r_t
                    ret_rms.update(ret)
                    rn = torch.clamp(r_t / torch.sqrt(ret_rms.var + 1e-8), -cfg.rew_clip, cfg.rew_clip)
                else:
                    rn = r_t
                S.append(obs); C.append(c); Aa.append(a); LP.append(lp); V.append(v); Rn.append(rn)
                t_roll += 1
                task_done = False
                if t_roll == env.horizon:                          # end of a rollout (time limit)
                    t_roll, k_roll = 0, k_roll + 1
                    if k_roll == env.rollouts_per_task:            # end of the task: cut the return, new task
                        k_roll, task_done = 0, True
                        if buf is not None:
                            buf.add(traj["prev"], traj["next"], traj["act"], traj["rew"])
                        t_traj = 0
                        env.reset_task(rng)
                        ret = torch.zeros(n, device=dev)
                    o2 = to(env.reset(rng))
                    if task_done:
                        h, c_next = agent.start(n, dev)
                        if cfg.task_input:
                            c_next = to(env.task())
                MK.append(1.0); BM.append(0.0 if task_done else 1.0)
                obs, c = o2, c_next
            v_last = pol(obs, c)[0]
        frames += n * T
        S, C, Aa, LP, V, Rn = (torch.stack(x) for x in (S, C, Aa, LP, V, Rn))      # (T, n, .)
        Vp = torch.cat([V, v_last[None]])
        BMt = torch.as_tensor(BM, device=dev)
        adv_t, gae = torch.zeros_like(Rn), torch.zeros(n, device=dev)
        for t in reversed(range(T)):                               # proper time limits: cut at the end of a task
            delta = Rn[t] + cfg.gamma * Vp[t + 1] - Vp[t]
            gae = (delta + cfg.gamma * cfg.gae_lambda * gae) * BMt[t]
            adv_t[t] = gae
        returns = adv_t + V
        adv = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-5)
        pol.state_rms.update(S.reshape(-1, d))
        pol.cond_rms.update(C.reshape(-1, cond))
        Sf, Cf, Af, Vf, Rf, ADf = (x.reshape(T * n, *x.shape[2:]) for x in (S, C, Aa, V, returns, adv))
        with torch.no_grad():                                      # before_update: log-probs under the new normalisers
            _, m_old, s_old = pol(Sf, Cf)
            LPf = pol.log_prob(m_old, s_old, Af)
        mb = (T * n) // cfg.ppo_minibatch
        for _ in range(cfg.ppo_epochs):
            perm = torch.randperm(T * n, generator=gen, device=dev)
            for k in range(cfg.ppo_minibatch):
                i = perm[k * mb:(k + 1) * mb]
                v, m, s = pol(Sf[i], Cf[i])
                lp = pol.log_prob(m, s, Af[i])
                ratio = torch.exp(lp - LPf[i])
                surr = torch.min(ratio * ADf[i], torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * ADf[i])
                v_clip = Vf[i] + (v - Vf[i]).clamp(-cfg.clip, cfg.clip)
                v_loss = 0.5 * torch.max(F.smooth_l1_loss(v, Rf[i], reduction="none"),
                                         F.smooth_l1_loss(v_clip, Rf[i], reduction="none")).mean()
                loss = cfg.value_coef * v_loss - surr.mean() - cfg.entropy_coef * pol.entropy(s).mean()
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(pol.parameters(), cfg.max_grad_norm)
                opt.step()
        n_up += 1
        if buf is not None and frames >= cfg.precollect and buf.n >= 1:
            for _ in range(cfg.vae_updates):
                loss_v, rec, kl = vae_loss(enc, dec, *buf.sample(rng, cfg.vae_batch_trajs, dev), cfg, gen)
                opt_v.zero_grad(); loss_v.backward()
                nn.utils.clip_grad_norm_(enc.parameters(), cfg.encoder_grad_norm)
                nn.utils.clip_grad_norm_(dec.parameters(), cfg.decoder_grad_norm)
                opt_v.step()
            if n_up % 50 == 0:
                vae_log.append({"frames": frames, "rec": rec, "kl": kl})
        if eval_fn is not None and eval_every and (n_up % max(1, eval_every // (n * T)) == 0):
            val = float(eval_fn(copy.deepcopy(agent).cpu()))
            hist.append({"frames": frames, "eval": val, "secs": time.time() - t0})
            if log:
                log(f"    frames {frames:9d}  eval {val:.1f}  ({time.time() - t0:.0f}s)")
    return agent.cpu(), {"history": hist, "secs": time.time() - t0, "updates": n_up, "frames": frames, "vae": vae_log}
