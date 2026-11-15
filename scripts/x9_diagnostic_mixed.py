"""X9 diagnostic 2 (inference only, no training): should a case store a holding for every instrument?

In ProtoHedge's SV world the gym credits each trade a_t with that step's hedge return: the spot bought at t pays
S_T - S_t, and the "option" bought at t is a fresh call that matures 4 steps later (world.py, ttm_steps = 4). The spot
holding is therefore a position, but the option "holding" (the sum of all past option trades) mixes expired and live
contracts. This script rolls out untrained 'distilled' case policies on the same 500 prototype states (as
x9_diagnostic.py) with each instrument stored either as Deep Hedging's trade or as Deep Hedging's post-trade holding,
and reports what Deep Hedging's option trades look like."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "src"))
import x8_regime_ph_orig as X8
X7 = X8.X7
import numpy as np
import pickle

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
X7.tf_setup()
import tensorflow as tf
from protorl.finance import tf_regime_proto as T
T.install()
K = 500
c = X7.base_config("SV", 800, ROOT / "results" / "x8" / "tmp")
world, val_world = X7.make_worlds(c)
P = X8.proto_paths("SV", seed, K, False)
dh, _ = X8.trained("SV", "dh", seed, 800, world, val_world)
X7.TEST_SEEDS = [41, 42]
tests = X7.test_worlds("SV")


def cv(x, a):
    k = max(1, int(np.ceil(a * len(x)))); return float(np.sort(x)[:k].mean())


def stats(g):
    return f"CVaR50 {cv(g, .5):+.5f}  CVaR5 {cv(g, .05):+.4f}  CVaR1 {cv(g, .01):+.4f}"


def rollout(w, policy):
    """numpy replica of the gym loop: trade a_t, holding delta += a_t, P&L a_t * hedges_t, cost |a_t| * cost_t."""
    m = w.data.market
    H, C, pay = np.asarray(m.hedges), np.asarray(m.cost), np.asarray(m.payoff)
    f = w.data.features.per_step
    price, tl = np.asarray(f["price"]), np.asarray(f["time_left"])
    n, S, I = H.shape
    delta = np.zeros((n, I)); pnl = np.zeros(n); cost = np.zeros(n); acts = np.zeros((n, S, I))
    for t in range(S):
        a = policy(delta, price[:, t, :], tl[:, t][:, None])
        acts[:, t] = a
        pnl += (a * H[:, t]).sum(1); cost += (np.abs(a) * C[:, t]).sum(1); delta = delta + a
    return pay + pnl - cost, acts, cost


d = pickle.load(open(P["ph"], "rb")); sc = d["scaler"]; Ps = d["prototypes"]; raw = sc.inverse_transform(Ps)
LB = np.full((1, 2), -5.0, np.float32); UB = np.full((1, 2), 5.0, np.float32)   # the world's action bounds


def dh_trade(delta, price, tl):
    out = dh.agent({"delta": tf.constant(delta, tf.float32), "price": tf.constant(price, tf.float32),
                    "time_left": tf.constant(tl, tf.float32)})[0]
    n = out.shape[0]
    return np.asarray(dh.softclip(out, tf.constant(np.repeat(LB, n, 0)), tf.constant(np.repeat(UB, n, 0))))


a_dh = dh_trade(raw[:, 0:2], raw[:, 2:4], raw[:, 4:5])   # Deep Hedging's trade at each prototype state
h_dh = raw[:, 0:2] + a_dh                                  # and its holding after that trade

for w_i, w in enumerate(tests):
    r = dh(w.tf_data)
    g_dh = np.asarray(r["gains"]).reshape(-1); A = np.asarray(r["actions"])            # [n, steps, 2]
    print(f"\n== test world {X7.TEST_SEEDS[w_i]} (n={len(g_dh)}), seed {seed}")
    print("Deep Hedging       ", stats(g_dh))
    o = A[:, :, 1]
    live = np.stack([o[:, max(0, t - 3):t + 1].sum(1) for t in range(o.shape[1])], 1)  # options bought in the last 4 steps
    cum = np.cumsum(o, 1)
    print("DH option trade per step, median over paths, steps 0,4,..,16:", np.round(np.median(o, 0)[::4], 3).tolist())
    print("  share of steps with a sell:", round(float(np.mean(o < 0)), 3),
          "| cumulative option holding at step 19, q10/50/90:", np.round(np.quantile(cum[:, -1], [.1, .5, .9]), 2).tolist(),
          "| live options at step 19, q10/50/90:", np.round(np.quantile(live[:, -1], [.1, .5, .9]), 2).tolist())
    for tau in (0.05, 0.2):
        def kern(delta, price, tl):
            x = sc.transform(np.concatenate([delta, price, tl], 1))
            d2 = ((x[:, None, :] - Ps[None, :, :]) ** 2).sum(-1) / tau
            d2 -= d2.min(1, keepdims=True); wgt = np.exp(-d2); return wgt / wgt.sum(1, keepdims=True)
        forms = {
            "trade, trade    (ProtoHedge's form)": lambda de, pr, tl: kern(de, pr, tl) @ a_dh,
            "holding, holding (X9's target form)": lambda de, pr, tl: kern(de, pr, tl) @ h_dh - de,
            "holding, trade   (spot held, option traded)": lambda de, pr, tl: np.stack(
                [kern(de, pr, tl) @ h_dh[:, 0] - de[:, 0], kern(de, pr, tl) @ a_dh[:, 1]], 1),
            "trade, holding   (control)": lambda de, pr, tl: np.stack(
                [kern(de, pr, tl) @ a_dh[:, 0], kern(de, pr, tl) @ h_dh[:, 1] - de[:, 1]], 1),
        }
        for name, pol in forms.items():
            g, acts, cost = rollout(w, pol)
            pos = np.cumsum(acts, 1); err = np.abs(pos - np.cumsum(A, 1)).mean((0, 1))
            print(f"tau {tau:<4} spot, option = {name:<44} {stats(g)}  mean cost {cost.mean():.5f}"
                  f"  mean |holding - DH| spot {err[0]:.3f} option {err[1]:.3f}")
    print(f"{'':9}Deep Hedging mean cost {np.asarray(r['cost']).mean():.5f}")
