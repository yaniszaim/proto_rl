"""TD3 under hidden regimes (stage B): per-regime libraries combined through the belief by a rule.

The regime is never observed. The exact tracker turns the executed actions and observed moves
into the belief b, which the critic sees (Q(s, b, a)) and which the combination rule uses:
    mu_i(s) from library i,  stakes k_i,  c = rule(mu, b, k) (no gradient),  a = sum_i c_i mu_i(s).
The actor loss -Q(s, b, a) is differentiated through the libraries only, so each library learns
from the decisions it takes part in, in proportion to its weight c_i.

Library cases are k-means medoids of warm-up states, pooled per regime by the tracker's most
likely regime (the agent never sees labels). Stakes come from the critic (second difference at a
certain belief, see actors/torch_rules.py) or, for diagnostics, from the exact model.
Everything else (recipe, truncation handling) follows td3.py.

Baselines (stage B2) use the same loop with rule="direct": the actor maps (state, observation) to the action
itself (a network given the belief, a single library over (state, belief), or a learned gate over the
libraries). With `history=W > 0` the observation is instead the last W-1 states and actions (no tracker).
"""
from __future__ import annotations

import copy
import time
from dataclasses import asdict

import numpy as np
import torch
from torch.nn import functional as F

from ..actors.torch_rules import MITable, critic_stakes, decision_weights
from ..filters.exact import ExactFilter
from .td3 import Replay, TD3Config, TwinCritic, refresh_prototype_actor


class BeliefAgent:
    """Learned libraries + combination rule (+ critic for stakes), usable as a rollout policy."""

    def __init__(self, actor, critic, s_scale: float, rule: str, env, stakes: str = "critic",
                 exact_stakes: np.ndarray | None = None, lam: float = 0.0, kappa: float | None = None,
                 mi: MITable | None = None, h: float = 0.2, history: int = 0):
        self.actor, self.critic, self.s_scale, self.rule = actor, critic, float(s_scale), rule
        self.history = int(history)
        self.env, self.stakes_mode, self.lam, self.kappa, self.h = env, stakes, lam, kappa, h
        self.exact = None if exact_stakes is None else torch.as_tensor(exact_stakes, dtype=torch.float32)
        self.mi = mi if mi is not None else (MITable(env) if rule == "siw" else None)

    def stakes(self, s: torch.Tensor, mu: torch.Tensor, critic=None) -> torch.Tensor | None:
        if self.rule in ("avg", "map"):
            return None
        if self.stakes_mode == "exact":
            return self.exact.expand(len(s), -1)
        critic = critic or self.critic
        return critic_stakes(lambda ss, e, a: critic.q1_only(ss / self.s_scale, e, a), s, mu, self.env.a_max, self.h)

    def weights(self, s: torch.Tensor, b: torch.Tensor, mu: torch.Tensor, critic=None) -> torch.Tensor:
        k = self.stakes(s, mu.detach(), critic)
        return decision_weights(self.rule, mu.detach(), b, k, self.mi, self.lam, self.kappa)

    def act_torch(self, s: torch.Tensor, b: torch.Tensor, actor=None, critic=None) -> torch.Tensor:
        actor = actor or self.actor
        if self.rule == "direct":                         # baselines: the actor maps (state, observation) to the action
            return actor(s, b)
        mu = actor.recommendations(s)
        return (self.weights(s, b, mu, critic) * mu).sum(1)

    def policy(self):
        if self.history:
            return self._history_policy()

        def act(t, x, b):
            with torch.no_grad():
                s = torch.as_tensor(np.asarray(x)[:, None], dtype=torch.float32)
                return self.act_torch(s, torch.as_tensor(b, dtype=torch.float32)).numpy().astype(float)
        return act

    def _history_policy(self):
        """Stateful policy for history agents: keeps each episode's last W-1 states and executed actions."""
        W1, a_max, state = self.history - 1, self.env.a_max, {}

        def act(t, x, b):
            x = np.asarray(x, dtype=float)
            if t == 0:
                state["hx"], state["ha"] = np.zeros((len(x), W1)), np.zeros((len(x), W1))
            obs = np.concatenate([state["hx"], state["ha"]], 1)
            with torch.no_grad():
                a = self.actor(torch.as_tensor(x[:, None], dtype=torch.float32),
                               torch.as_tensor(obs, dtype=torch.float32)).numpy().astype(float)
            a = np.clip(a, -a_max, a_max)
            state["hx"] = np.concatenate([state["hx"][:, 1:], x[:, None]], 1)
            state["ha"] = np.concatenate([state["ha"][:, 1:], a[:, None]], 1)
            return a
        return act


def train_td3_belief(env, make_actor, cfg: TD3Config, seed: int, rule: str, *, stakes: str = "critic",
                     exact_stakes: np.ndarray | None = None, lam: float = 0.0, kappa: float | None = None,
                     eval_fn=None, log=print, history: int = 0, model_env=None):
    """Train with the regime hidden. `rule` in {siw, stakes, avg, map} combines per-regime libraries; "direct"
    lets the actor act on (state, observation) itself. Returns (agent, info).

    `make_actor(states, labels)` builds rule actors (labels: the tracker's most likely regime); direct actors are
    built as `make_actor(states, observations)`. `history=W` replaces the belief by the last W-1 states and
    actions in the observation (direct actors only). `model_env` is the world as the agent believes it (stage C:
    fitted from data); the tracker and SIW's information term use it, while the dynamics stay those of `env`.
    The default is the true world (the exact tracker)."""
    if history and rule != "direct":
        raise ValueError("history observations are for direct actors only")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    R, H, n_env, a_max = env.R, env.horizon, cfg.n_envs, env.a_max
    T = env.T_arr
    model_env = env if model_env is None else model_env
    filt = ExactFilter(model_env)
    W1 = history - 1 if history else 0
    obs_dim = 2 * W1 if history else R
    buf = Replay(cfg.total_steps + n_env, obs_dim)
    mi = MITable(model_env) if rule == "siw" else None

    def reset(k):
        return rng.uniform(env.x0_low, env.x0_high, k), rng.choice(R, size=k, p=env.initial_belief()), filt.initial(k)

    x, z, b = reset(n_env)
    t = np.zeros(n_env, dtype=int)
    hx, ha = np.zeros((n_env, W1)), np.zeros((n_env, W1))      # history agents only

    def observe():
        return np.concatenate([hx, ha], 1) if history else b

    warm_s, warm_b = [], []
    agent = actor_t = critic_t = opt_a = opt_c = None
    hist, n_updates, steps, t0 = [], 0, 0, time.time()
    n_refreshed = 0
    while steps < cfg.total_steps:
        if agent is None:
            a = rng.uniform(-a_max, a_max, n_env)
        else:
            with torch.no_grad():
                a = agent.act_torch(torch.as_tensor(x[:, None], dtype=torch.float32),
                                    torch.as_tensor(observe(), dtype=torch.float32)).numpy()
            a = np.clip(a + cfg.expl_noise * a_max * rng.standard_normal(n_env), -a_max, a_max)
        x2, cost = env.step(x, a, z, rng.standard_normal(n_env))
        b2 = filt.update(b, x, a, x2)                       # the tracker sees the executed action
        z2 = np.minimum((rng.random(n_env)[:, None] > np.cumsum(T[z], axis=1)).sum(1), R - 1)
        o = observe()
        if history:                                         # the next observation includes this step
            hx, ha = np.concatenate([hx[:, 1:], x[:, None]], 1), np.concatenate([ha[:, 1:], a[:, None]], 1)
        buf.add(x, o, a, -cfg.reward_scale * cost, x2, np.concatenate([hx, ha], 1) if history else b2)
        if agent is None:
            warm_s.append(x.copy()); warm_b.append(o.copy())
        x, z, b, t = x2, z2, b2, t + 1
        done = t >= H
        if done.any():
            k = int(done.sum())
            x[done], z[done], b[done] = reset(k)
            hx[done], ha[done] = 0.0, 0.0
            t[done] = 0
        steps += n_env

        if agent is not None and n_refreshed < len(cfg.refresh_steps) and steps >= cfg.refresh_steps[n_refreshed]:
            lo = max(0, buf.n - cfg.refresh_window)          # cases pooled by the tracker's most likely regime
            s_rec, o_rec = buf.s[lo:buf.n, 0].astype(float), buf.c[lo:buf.n].astype(float)
            if rule == "direct":
                agent.actor = refresh_prototype_actor(agent.actor, lambda st, _l: make_actor(st, o_rec), s_rec, None)
            else:
                agent.actor = refresh_prototype_actor(agent.actor, make_actor, s_rec, o_rec.argmax(1))
            actor_t = copy.deepcopy(agent.actor)
            for p in actor_t.parameters():
                p.requires_grad_(False)
            opt_a = torch.optim.Adam(agent.actor.parameters(), lr=cfg.lr_actor)
            n_refreshed += 1
        if agent is None and steps >= cfg.warmup:
            ws, wb = np.concatenate(warm_s), np.concatenate(warm_b)
            actor = make_actor(ws, wb) if rule == "direct" else make_actor(ws, wb.argmax(1))
            critic = TwinCritic(1 + obs_dim + 1, cfg.hidden)
            agent = BeliefAgent(actor, critic, float(ws.std()), rule, model_env, stakes, exact_stakes, lam, kappa, mi,
                                history=history)
            actor_t, critic_t = copy.deepcopy(actor), copy.deepcopy(critic)
            for p in list(actor_t.parameters()) + list(critic_t.parameters()):
                p.requires_grad_(False)
            opt_a = torch.optim.Adam(actor.parameters(), lr=cfg.lr_actor)
            opt_c = torch.optim.Adam(critic.parameters(), lr=cfg.lr_critic)
            continue
        if agent is None:
            continue

        for _ in range(n_env):
            s, bb, aa, r, s2, bb2 = buf.sample(rng, cfg.batch)
            sn, s2n = s / agent.s_scale, s2 / agent.s_scale
            with torch.no_grad():
                noise = (cfg.policy_noise * a_max * torch.randn_like(aa)).clamp(-cfg.noise_clip * a_max,
                                                                               cfg.noise_clip * a_max)
                a2 = (agent.act_torch(s2, bb2, actor=actor_t, critic=critic_t) + noise).clamp(-a_max, a_max)
                q1t, q2t = critic_t(s2n, bb2, a2)
                y = r + cfg.gamma * torch.minimum(q1t, q2t)
            q1, q2 = agent.critic(sn, bb, aa)
            loss_c = F.mse_loss(q1, y) + F.mse_loss(q2, y)
            opt_c.zero_grad(set_to_none=True)
            loss_c.backward()
            opt_c.step()
            n_updates += 1
            if n_updates % cfg.policy_delay == 0:
                loss_a = -agent.critic.q1_only(sn, bb, agent.act_torch(s, bb)).mean()
                opt_a.zero_grad(set_to_none=True)
                loss_a.backward()
                opt_a.step()
                with torch.no_grad():
                    for net, tgt in ((agent.actor, actor_t), (agent.critic, critic_t)):
                        for p, pt in zip(net.parameters(), tgt.parameters()):
                            pt.mul_(1 - cfg.polyak).add_(cfg.polyak * p)
        if eval_fn is not None and (steps // n_env) % (cfg.eval_every // n_env) == 0:
            val = float(eval_fn(agent))
            hist.append({"steps": steps, "eval": val, "secs": time.time() - t0})
            log(f"    step {steps:7d}  eval {val:.4f}  ({time.time() - t0:.0f}s)")
    return agent, {"history": hist, "config": asdict(cfg), "updates": n_updates, "secs": time.time() - t0,
                   "rule": rule, "stakes": stakes, "lam": lam, "kappa": kappa, "history_window": history}
