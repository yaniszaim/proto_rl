"""Periodic-review lost-sales inventory with a positive lead time (the canonical system of Zipkin 2008).

Events in each period t: the order placed L periods ago arrives and joins on-hand stock; a new order q_t is placed;
demand D_t is met from on-hand stock as far as possible, the rest is lost. Costs: h per unit left at the end of the
period and p per unit of lost demand. The state is (on-hand after arrival, the L - 1 orders still in transit), and the
inventory position is on-hand plus all outstanding orders, including the one just placed... before ordering it is
on-hand plus the L - 1 orders in transit.

Policies (parameters as in the literature):
    base-stock B^S        q = (S - IP)^+
    constant order C^r    q = r
    capped base-stock     q = min((S - IP)^+, r)                         (Xin 2021)
    PIL (projected inventory level) q = (tau - E[on-hand at the arrival of this order, before it arrives])^+,
                                                                     (van Jaarsveld & Arts 2021)
"""
from __future__ import annotations

import numpy as np


def simulate(policy, demand: np.ndarray, L: int, h: float, p: float, init_onhand: float = 0.0,
             warmup: int = 0) -> dict:
    """Simulate one demand path. `policy(onhand, pipeline, t)` returns the order (pipeline: arrivals in 1..L-1)."""
    T = len(demand)
    pipe = [0.0] * L                      # pipe[k]: arrives at the start of period t + k (k = 0 arrives now)
    onhand = init_onhand
    cost = np.zeros(T)
    lost = np.zeros(T)
    sales = np.zeros(T)
    orders = np.zeros(T)
    for t in range(T):
        onhand += pipe.pop(0)             # arrival of the order placed L periods ago
        q = max(0.0, float(policy(onhand, pipe, t)))
        pipe.append(q)                    # arrives at the start of period t + L
        orders[t] = q
        d = demand[t]
        s = min(onhand, d)
        sales[t] = s
        lost[t] = d - s
        onhand -= s
        cost[t] = h * onhand + p * lost[t]
    return {"cost": cost[warmup:], "lost": lost, "sales": sales, "orders": orders}


def base_stock(S: float):
    return lambda onhand, pipe, t: S - onhand - sum(pipe)


def constant_order(r: float):
    return lambda onhand, pipe, t: r


def capped_base_stock(S: float, r: float):
    return lambda onhand, pipe, t: min(max(S - onhand - sum(pipe), 0.0), r)


def onhand_step(dist: np.ndarray, pmf: np.ndarray) -> np.ndarray:
    """One period of lost-sales demand applied to an on-hand distribution (support 0..len-1)."""
    n = len(dist)
    new = np.zeros(n)
    cdf_below = np.concatenate([[0.0], np.cumsum(pmf[: n - 1])])          # P(D < i) for i = 0..n-1
    for i in np.flatnonzero(dist > 1e-15):
        if i:
            new[1:i + 1] += dist[i] * pmf[:i][::-1]                       # demand d < i leaves i - d
        new[0] += dist[i] * (1.0 - cdf_below[i])                          # demand >= i empties the shelf
    return new


def projected_onhand(onhand: float, pipe: list, pmf_fn, horizon_pmfs=None) -> float:
    """E[on-hand just before the order placed now arrives]: apply the demand of the L periods t..t+L-1 to the current
    on-hand (after this period's arrival), adding the in-transit orders as they arrive. `pmf_fn(k)` is the demand pmf of
    period t + k (integer support)."""
    n = int(round(onhand + sum(pipe))) + 1
    dist = np.zeros(n)
    dist[int(round(onhand))] = 1.0
    for k in range(len(pipe) + 1):
        pmf = pmf_fn(k)
        if len(pmf) < len(dist):
            pmf = np.pad(pmf, (0, len(dist) - len(pmf)))
        dist = onhand_step(dist, pmf)
        if k < len(pipe):
            a = int(round(pipe[k]))
            if a:
                dist = np.concatenate([np.zeros(a), dist])
    return float((np.arange(len(dist)) * dist).sum())


def pil(tau: float, pmf_fn):
    return lambda onhand, pipe, t: tau - projected_onhand(onhand, pipe, lambda k: pmf_fn(t, k))
