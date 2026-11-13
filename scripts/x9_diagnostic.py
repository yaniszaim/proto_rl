"""X9 diagnostic (inference only, no training): where does ProtoHedge lose to Deep Hedging in the tails, and does a
case library that stores target holdings (instead of trades) track Deep Hedging better?

Loads X7's trained SV Deep Hedging and ProtoHedge for one model seed from the training cache, evaluates on X8's
development test worlds, and rolls out untrained 'distilled' case policies in numpy: the same 500 prototype states,
each carrying Deep Hedging's trade (trade form) or Deep Hedging's post-trade holding (target form)."""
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
ph, _ = X8.trained("SV", "ph", seed, 800, world, val_world, K=K, extra={"path": str(P["ph"])})
X7.TEST_SEEDS = [41, 42]
tests = X7.test_worlds("SV")


def cv(x, a):
    k = max(1, int(np.ceil(a * len(x)))); return float(np.sort(x)[:k].mean())


def feats(w):
    f = w.data.features.per_step
    return np.asarray(f["price"]), np.asarray(f["time_left"])


def rollout(w, policy):
    """numpy replica of the gym loop: trade a_t, holding delta += a_t, P&L a_t * hedges_t, cost |a_t| * cost_t."""
    m = w.data.market
    H, C, pay = np.asarray(m.hedges), np.asarray(m.cost), np.asarray(m.payoff)
    price, tl = feats(w)
    n, S, I = H.shape
    delta = np.zeros((n, I)); pnl = np.zeros(n); cost = np.zeros(n); acts = np.zeros((n, S, I))
    for t in range(S):
        a = policy(delta, price[:, t, :], tl[:, t][:, None])
        acts[:, t] = a
        pnl += (a * H[:, t]).sum(1); cost += (np.abs(a) * C[:, t]).sum(1); delta = delta + a
    return pay + pnl - cost, acts


def stats(g):
    return f"CVaR50 {cv(g, .5):+.5f}  CVaR5 {cv(g, .05):+.4f}  CVaR1 {cv(g, .01):+.4f}"


# prototypes (standardised) -> raw states; Deep Hedging's trade at each prototype state
d = pickle.load(open(P["ph"], "rb")); sc = d["scaler"]; Ps = d["prototypes"]; raw = sc.inverse_transform(Ps)
LB = np.full((1, 2), -5.0, np.float32); UB = np.full((1, 2), 5.0, np.float32)   # the world's action bounds
def dh_trade(delta, price, tl):
    out = dh.agent({"delta": tf.constant(delta, tf.float32), "price": tf.constant(price, tf.float32),
                    "time_left": tf.constant(tl, tf.float32)})[0]
    n = out.shape[0]
    return np.asarray(dh.softclip(out, tf.constant(np.repeat(LB, n, 0)), tf.constant(np.repeat(UB, n, 0))))
a_dh_proto = dh_trade(raw[:, 0:2], raw[:, 2:4], raw[:, 4:5])
h_dh_proto = raw[:, 0:2] + a_dh_proto                  # Deep Hedging's holding after its trade at the prototype state

for w_i, w in enumerate(tests):
    r_dh = dh(w.tf_data); r_ph = ph(w.tf_data)
    g_dh = np.asarray(r_dh["gains"]).reshape(-1); g_ph = np.asarray(r_ph["gains"]).reshape(-1)
    A_dh = np.asarray(r_dh["actions"]); A_ph = np.asarray(r_ph["actions"])
    g_chk, _ = rollout(w, lambda de, pr, tl: dh_trade(de, pr, tl))
    print(f"\n== test world {X7.TEST_SEEDS[w_i]} (n={len(g_dh)}), seed {seed}")
    print(f"numpy replica of DH matches gym: max |diff| = {np.abs(g_chk - g_dh).max():.2e}")
    print("DH ", stats(g_dh)); print("PH ", stats(g_ph))
    pos_dh = np.cumsum(A_dh, 1); pos_ph = np.cumsum(A_ph, 1)
    err = np.abs(pos_ph - pos_dh)                          # [n, steps, 2]
    worst = np.argsort(g_ph)[: int(0.05 * len(g_ph))]
    print("mean |holding PH - DH| by step (spot, option):")
    print("  all  :", np.round(err.mean(0)[::4], 3).tolist())
    print("  worst5% PH paths:", np.round(err[worst].mean(0)[::4], 3).tolist())
    S = np.asarray(w.data.features.per_step["spot"]); m = w.data.market
    lr = np.diff(np.log(S), axis=1); rv = lr.std(1)
    dg = g_ph - g_dh
    mny = S[:, -1] / S[:, 0]
    print(f"final moneyness S_19/S_0: all paths q10/50/90 = {np.round(np.quantile(mny,[.1,.5,.9]),3).tolist()}; "
          f"PH worst-5% q10/50/90 = {np.round(np.quantile(mny[worst],[.1,.5,.9]),3).tolist()}")
    print(f"corr(PH-DH gain, realised vol) = {np.corrcoef(dg, rv)[0, 1]:+.3f};  share of PH worst-5% paths in top-"
          f"quintile realised vol = {np.mean(rv[worst] > np.quantile(rv, .8)):.2f}")
    # distilled case policies, no training
    for tau in (0.02, 0.05, 0.2):
        def kern(delta, price, tl):
            x = sc.transform(np.concatenate([delta, price, tl], 1))
            d2 = ((x[:, None, :] - Ps[None, :, :]) ** 2).sum(-1) / tau
            d2 -= d2.min(1, keepdims=True); wgt = np.exp(-d2); return wgt / wgt.sum(1, keepdims=True)
        g_tr, _ = rollout(w, lambda de, pr, tl: kern(de, pr, tl) @ a_dh_proto)
        g_tg, _ = rollout(w, lambda de, pr, tl: kern(de, pr, tl) @ h_dh_proto - de)
        print(f"tau {tau:<5} distilled trade form : {stats(g_tr)}")
        print(f"tau {tau:<5} distilled target form: {stats(g_tg)}")
