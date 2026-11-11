"""Regime-aware ProtoHedge on top of ProtoHedge's ORIGINAL TensorFlow code (protohedge-main, imported as `deephedging`
through the .ph_pkg shim). Nothing in the original files is modified.

  RegimeProtoAgent   one original ClusteredProtoLayer (fixed real prototypes, the Dense(32)-Dense(D) encoder, soft-clipped
                     learned actions) per regime, all on the same standardised market features; the trade is
                     sum_i c_i(b) a_i(x), with b the HMM belief (a per-step feature) and
                       stakes: c_i proportional to b_i k_i  (k_i proportional to the regime's return variance; P4)
                       avg:    c = b
                       map:    one-hot on the more likely regime
                     A convex combination of soft-clipped actions stays inside the trade bounds, so the gym's own
                     soft-clip is skipped exactly as for ProtoHedge (agent_type "protopnet").
  install()          makes the gym's AgentFactory build a RegimeProtoAgent when config.gym.agent.regime_paths is set.
  add_belief()       adds the causal 2-state HMM belief P(volatile) before each decision as a per-step feature.
  extract_libraries() the authors' prototype extraction (KMeans medoids of Deep-Hedging-visited states, standardised),
                     run per regime, with one shared scaler.
"""
from __future__ import annotations

import pickle

import numpy as np


def path_beliefs(hmm, r: np.ndarray) -> np.ndarray:
    """P(volatile) before each decision from the returns observed so far on the path (causal); (n, steps)."""
    w, v = np.linalg.eig(hmm.A.T)
    pi = np.abs(np.real(v[:, np.argmin(np.abs(w - 1))]))
    b = np.tile(pi / pi.sum(), (len(r), 1))
    out = np.empty(r.shape)
    for t in range(r.shape[1]):
        out[:, t] = b[:, 1]
        l = np.exp(-0.5 * (r[:, t:t + 1] - hmm.mean) ** 2 / hmm.var) / np.sqrt(hmm.var)
        q = b * l
        b = (q / q.sum(1, keepdims=True)) @ hmm.A
    return out


def returns(world) -> np.ndarray:
    s = np.asarray(world.details.spot_all, dtype=float)
    return np.diff(np.log(s), axis=1)


def add_belief(world, hmm) -> None:
    from deephedging.base import tf_dict
    b = path_beliefs(hmm, returns(world)).astype(world.np_dtype)
    assert b.shape == world.data.features.per_step["time_left"].shape
    world.data.features.per_step["belief"] = b
    world.tf_data = tf_dict(features=world.data.features, market=world.data.market, dtype=world.tf_dtype)


def visited_states(gym, world, features: list[str]) -> np.ndarray:
    """States visited by a trained agent on `world`, columns in the order the agents concatenate them: sorted feature
    names, each feature's instrument columns in turn (delta = position before the trade, as in the authors' notebook)."""
    r = gym(world.tf_data)
    actions = r["actions"].numpy()
    delta = np.cumsum(actions, axis=1) - actions
    f = world.data.features.per_step
    cols = []
    for k in sorted(features):
        a = delta if k == "delta" else np.asarray(f[k])
        a = a if a.ndim == 3 else a[..., None]
        cols += [a[:, :, j].reshape(-1) for j in range(a.shape[2])]
    return np.stack(cols, 1)


def medoids(Xs: np.ndarray, K: int) -> np.ndarray:
    """The authors' procedure: KMeans(K, random_state=0, n_init='auto'), the real point closest to each centre."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import pairwise_distances_argmin_min
    km = KMeans(n_clusters=K, random_state=0, n_init="auto")
    lab = km.fit_predict(Xs)
    out = []
    for c in range(K):
        pts = Xs[lab == c]
        if len(pts):
            idx, _ = pairwise_distances_argmin_min(km.cluster_centers_[c].reshape(1, -1), pts)
            out.append(pts[idx[0]])
    return np.stack(out, 0)


def extract_libraries(X: np.ndarray, belief: np.ndarray, K_per: int, paths: list, min_states: int) -> None:
    """Per-regime libraries from visited states X (raw), assigned by the belief at the state (> 0.5: volatile);
    a regime with fewer than min_states states takes the min_states states with the highest belief in it (X2's
    rule). One StandardScaler on all states, shared by the libraries."""
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(X)
    Xs = sc.transform(X)
    for i, path in enumerate(paths):
        p_i = belief if i == 1 else 1 - belief
        m = p_i > 0.5 if i == 1 else p_i >= 0.5
        if m.sum() < min_states:
            m = np.zeros(len(p_i), bool)
            m[np.argsort(-p_i)[:min_states]] = True
        P = medoids(Xs[m], K_per)
        with open(path, "wb") as fh:
            pickle.dump({"prototypes": P, "scaler": sc, "n_states": int(m.sum())}, fh)


def install() -> None:
    """Patch the gym's AgentFactory (the name bound in deephedging.gym) once."""
    import deephedging.gym as G
    if getattr(G, "_regime_installed", False):
        return
    orig = G.AgentFactory

    def factory(nInst, config, name=None, dtype=None):
        if config("regime_paths", None, help="R12/X8: per-regime prototype files") is not None:
            return _agent_class()(nInst, config, name=name)
        return orig(nInst, config, name=name) if dtype is None else orig(nInst, config, name=name, dtype=dtype)

    G.AgentFactory = factory
    G._regime_installed = True


_CLS = None


def _agent_class():
    global _CLS
    if _CLS is not None:
        return _CLS
    import tensorflow as tf
    from deephedging.layers import ClusteredProtoLayer

    class RegimeProtoAgent(tf.keras.layers.Layer):
        def __init__(self, nInst, config, name=None):
            super().__init__(name=name)
            features = config("features", ["price", "delta", "time_left"], list)
            paths = config("regime_paths", None)
            self.rule = config("rule", "stakes", ["stakes", "avg", "map"])
            stakes = np.asarray(config("stakes", [1.0, 1.0], list), dtype=np.float32)
            self.belief_name = config("belief_feature", "belief", str)
            config("agent_type", "feed_forward")   # read with the gym's default; the run sets "protopnet"
            libs = [pickle.load(open(p, "rb")) for p in paths]
            sc = libs[0]["scaler"]
            self.feature_mean = tf.constant(sc.mean_, dtype=tf.float32)
            self.feature_std = tf.constant(sc.scale_, dtype=tf.float32)
            self.stakes = tf.constant(stakes / stakes.sum(), dtype=tf.float32)
            self.nInst = int(nInst)
            self.features = sorted(features)
            self.layers_ = [ClusteredProtoLayer(nInst=self.nInst, prototypes=d["prototypes"], config=config,
                                                name=f"{name}_regime{i}") for i, d in enumerate(libs)]
            config.done()

        def weights_of(self, p):
            b = tf.concat([1.0 - p, p], axis=-1)                                  # [B, 2]
            if self.rule == "stakes":
                w = b * self.stakes[tf.newaxis, :]
                return w / tf.reduce_sum(w, axis=-1, keepdims=True)
            if self.rule == "avg":
                return b
            return tf.one_hot(tf.cast(p[:, 0] > 0.5, tf.int32), 2)

        def call(self, all_features, training=False):
            x = tf.concat([all_features[k] for k in self.features], axis=-1)
            x = (x - self.feature_mean) / self.feature_std
            p = tf.reshape(all_features[self.belief_name], [-1, 1])
            mus = tf.stack([l(x) for l in self.layers_], axis=-1)                 # [B, nInst, R]
            c = self.weights_of(p)                                                # [B, R]
            return tf.reduce_sum(mus * c[:, tf.newaxis, :], axis=-1), None

        @property
        def is_recurrent(self):
            return False

        @property
        def has_initial_delta(self):
            return False

        @property
        def nFeatures(self):
            return len(self.features) + 1

        @property
        def available_features(self):
            return list(self.features) + [self.belief_name]

        @property
        def public_features(self):
            return list(self.features) + [self.belief_name]

        @property
        def num_trainable_weights(self):
            return int(np.sum([np.prod(w.shape) for w in self.trainable_weights]))

        @property
        def description(self):
            return f"RegimeProtoAgent ({self.rule}) with {len(self.layers_)} libraries for {self.nInst} instruments"

    _CLS = RegimeProtoAgent
    return _CLS
