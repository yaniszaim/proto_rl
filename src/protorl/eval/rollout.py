"""Roll out a policy on a scenario tape with the exact regime tracker.

Policies are callables:
    policy(t, x, b) -> a          ordinary agents: see only the state and the belief
    policy(t, x, b, z) -> a       oracle agents (rollout(..., oracle=True)): also see the true regime
The rollout clips actions to the feasible set, feeds the executed action to the filter, and
records discounted cost, belief entropy and switch-detection delays.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..filters.exact import ExactFilter, entropy


@dataclass
class RolloutResult:
    costs: np.ndarray                 # (N,) discounted cost per episode (lower is better)
    belief_entropy: float             # mean belief entropy over steps and episodes (nats)
    delays: np.ndarray                # detection delays (steps) of detected switches
    n_switches: int
    n_missed: int
    saturation: float                 # fraction of steps whose requested action hit the bounds
    extras: dict = field(default_factory=dict)

    @property
    def mean(self) -> float:
        return float(self.costs.mean())

    @property
    def se(self) -> float:
        return float(self.costs.std(ddof=1) / np.sqrt(len(self.costs)))

    @property
    def mean_delay(self) -> float:
        return float(self.delays.mean()) if len(self.delays) else float("nan")

    @property
    def miss_rate(self) -> float:
        return self.n_missed / self.n_switches if self.n_switches else float("nan")

    def summary(self) -> dict:
        return {
            "cost_mean": self.mean,
            "cost_se": self.se,
            "belief_entropy": self.belief_entropy,
            "detection_delay_mean": self.mean_delay,
            "detection_miss_rate": self.miss_rate,
            "n_switches": self.n_switches,
            "saturation": self.saturation,
        }


def detection_delays(B: np.ndarray, Z: np.ndarray, threshold: float = 0.8, consecutive: int = 2):
    """Delay after each true switch until the belief in the new regime exceeds `threshold`
    for `consecutive` steps. Switches not detected before the next switch (or the end of the
    episode) are counted as missed (censored), never silently dropped."""
    H, N, _ = B.shape
    delays, n_sw, n_miss = [], 0, 0
    for n in range(N):
        z = Z[:, n]
        sw = np.nonzero(z[1:] != z[:-1])[0] + 1
        ends = list(sw[1:]) + [H]
        for ts, te in zip(sw, ends):
            n_sw += 1
            ok = B[ts:te, n, z[ts]] > threshold
            if len(ok) >= consecutive:
                win = np.ones(len(ok) - consecutive + 1, dtype=bool)
                for k in range(consecutive):
                    win &= ok[k:len(ok) - consecutive + 1 + k]
                hit = np.nonzero(win)[0]
            else:
                hit = np.array([], dtype=int)
            if len(hit):
                delays.append(int(hit[0]))
            else:
                n_miss += 1
    return np.asarray(delays, dtype=float), n_sw, n_miss


def rollout(env, tape, policy, *, oracle: bool = False, filt=None, track_delays: bool = True,
            b0: np.ndarray | None = None) -> RolloutResult:
    """`b0` overrides the starting belief (robustness checks); by default it is the stationary law of T."""
    filt = filt or ExactFilter(env)
    N, H = tape.n, env.horizon
    x = tape.x0.copy()
    b = filt.initial(N) if b0 is None else np.tile(np.asarray(b0, dtype=float), (N, 1))
    cost = np.zeros(N)
    disc = 1.0
    B = np.empty((H, N, b.shape[1]))                  # the tracker's regimes (a fitted model may have fewer)
    sat = 0.0
    for t in range(H):
        z = tape.z[t]
        a_req = policy(t, x, b, z) if oracle else policy(t, x, b)
        a_req = np.asarray(a_req, dtype=float)
        sat += float(np.mean(np.abs(a_req) > env.a_max + 1e-12))
        a = env.clip(a_req)
        x_next, c = env.step(x, a, z, tape.eps[t])
        cost += disc * c
        disc *= env.gamma
        B[t] = b
        b = filt.update(b, x, a, x_next)
        x = x_next
    if track_delays:
        delays, n_sw, n_miss = detection_delays(B, tape.z)
    else:
        delays, n_sw, n_miss = np.array([]), 0, 0
    return RolloutResult(
        costs=cost,
        belief_entropy=float(entropy(B).mean()),
        delays=delays,
        n_switches=n_sw,
        n_missed=n_miss,
        saturation=sat / H,
    )
