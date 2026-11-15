"""X9: case-based hedgers built on ProtoHedge's original prototype layer (protohedge-main, unmodified).

`CaseHedgeAgent` generalises ProtoHedge's ProtoAgent along three model choices of ours:

  form   'trade'   the value stored with case k is a trade, as in ProtoHedge: a(x) = sum_k w_k(x) v_k
         'target'  the value stored with case k is the holding to reach: a(x) = sum_k w_k(x) v_k - delta(x),
                   where delta(x) is the current holding (the gym's `delta` feature). The gym adds the trade to the
                   holding, so this agent holds sum_k w_k(x) v_k after each trade.
  libs   one library (its features may include the belief), or one library per regime combined through the belief
         by `rule` (stakes | avg | map), as in X8.
  init   'random'  ProtoHedge's initialisation of the case values (Keras random_normal)
         'teacher' v_k starts at Deep Hedging's value at case k's state (its trade, or its holding after the trade),
                   read from the library file's `teacher_<form>` entry, written by scripts/x9_case_hedge.py.

  metric 'learned'  the original ClusteredProtoLayer: a learned 32-unit projection of the standardised features, then
                   softmax of minus the squared distance to each case
         'residual' our subclass of it: the projection is x / sqrt(tau) plus the same MLP with its last layer starting
                   at zero, so training starts from a Gaussian kernel on the standardised features and learns a
                   correction (the X9 diagnostic's untrained kernel)

  rate   'one'     (target form) trade to the weighted case holding
         'learned' trade a learned fraction rho_i of the way, per instrument: a = rho * (sum_k w_k v_k - delta), rho in
                   (0, 1) through a sigmoid, starting at `case_rate_init`. The case value is then the holding to aim for
                   (partial adjustment towards an aim portfolio, as in Garleanu and Pedersen 2013)
  state  'full'    cases are matched on all agent features, the current holding included (ProtoHedge's choice)
         'market'  cases are matched on the market state only (all features but `delta`): the same case states, with
                   their holding coordinates dropped from the similarity

The case values pass through the layer's soft clip, as in ProtoHedge. Everything else (gym, world, trainer, objective)
is ProtoHedge's code, unchanged.
"""
from __future__ import annotations

import pickle

import numpy as np

SIZES = {"belief": 1, "delta": 2, "price": 2, "time_left": 1}     # feature widths in the SV world (2 instruments)


def sizes(n_inst: int) -> dict:
    """Feature widths for n_inst hedging instruments (SV: 2, giving SIZES; Black-Scholes and SPY: 1)."""
    return {"belief": 1, "delta": n_inst, "price": n_inst, "time_left": 1}


def install() -> None:
    """Route agent configs that carry `case_form` to CaseHedgeAgent; keep X8's regime agent and ProtoHedge's agents."""
    import deephedging.gym as G
    from protorl.finance import tf_regime_proto as T
    T.install()                                             # X8's patch first (regime_paths), then ours on top
    if getattr(G, "_case_installed", False):
        return
    prev = G.AgentFactory

    def factory(nInst, config, name=None, dtype=None):
        if config("case_form", None, help="X9: 'trade' or 'target'") is not None:
            return _agent_class()(nInst, config, name=name)
        return prev(nInst, config, name=name) if dtype is None else prev(nInst, config, name=name, dtype=dtype)

    G.AgentFactory = factory
    G._case_installed = True


def inverse_softclip(layer, v: np.ndarray) -> np.ndarray:
    """Unbounded weights u with layer.softclip(u) = v (v strictly inside the layer's bounds)."""
    import tensorflow as tf
    lb, ub = layer.lbnd.numpy(), layer.ubnd.numpy()
    rel = np.clip((v - lb) / (ub - lb), 1e-4, 1 - 1e-4).astype(np.float32)
    u = layer.softclip.softclip.inverse(tf.constant(rel)).numpy() * (ub - lb) + lb
    return u.astype(np.float32)


_RES = None


def _residual_layer_class():
    global _RES
    if _RES is not None:
        return _RES
    import tensorflow as tf
    from deephedging.layers import ClusteredProtoLayer

    class ResidualMetricProtoLayer(ClusteredProtoLayer):
        def __init__(self, nInst, prototypes, config, tau, name=None):
            super().__init__(nInst, prototypes, config, name=name)
            self.pre_mlp(self.prototypes[:1])                                     # build the projection now
            last = self.pre_mlp.layers[-1]
            last.kernel.assign(tf.zeros_like(last.kernel))
            last.bias.assign(tf.zeros_like(last.bias))
            self.metric_scale = self.add_weight(name="metric_scale", shape=(), trainable=True,
                                                initializer=tf.constant_initializer(1.0 / np.sqrt(tau)))

        def call(self, x):
            xl = self.metric_scale * x + self.pre_mlp(x)
            pl = self.metric_scale * self.prototypes + self.pre_mlp(self.prototypes)
            d = tf.reduce_sum(tf.square(xl[:, tf.newaxis, :] - pl[tf.newaxis, :, :]), axis=2)
            w = tf.nn.softmax(-d, axis=1)
            return tf.matmul(w, self.softclip(self.prototype_actions_unbounded, self.lbnd, self.ubnd))

    _RES = ResidualMetricProtoLayer
    return _RES


_CLS = None


def _agent_class():
    global _CLS
    if _CLS is not None:
        return _CLS
    import tensorflow as tf
    from deephedging.layers import ClusteredProtoLayer

    class CaseHedgeAgent(tf.keras.layers.Layer):
        def __init__(self, nInst, config, name=None):
            super().__init__(name=name)
            self.form = config("case_form", None)                 # same default as the factory's read
            assert self.form in ("trade", "target"), self.form
            features = config("features", ["price", "delta", "time_left"], list)
            paths = config("case_paths", None, list, "one library file, or one per regime")
            self.rule = config("rule", "stakes", ["stakes", "avg", "map"])
            stakes = np.asarray(config("stakes", [1.0, 1.0], list), dtype=np.float32)
            init = config("case_init", "random", ["random", "teacher"])
            metric = config("case_metric", "learned", ["learned", "residual"])
            tau = config("case_tau", 0.2, float)
            self.rate_mode = config("case_rate", "one", ["one", "learned"], "X9: trade all ('one') or a learned "
                                    "fraction of the way to the weighted case holding")
            rate0 = config("case_rate_init", 0.9, float, "X9: starting fraction for case_rate 'learned'")
            state = config("case_state", "full", ["full", "market"], "X9: match cases on all features or on the "
                           "market state only")
            self.belief_name = config("belief_feature", "belief", str)
            config("agent_type", "feed_forward")          # read with the gym's default; runs set "protopnet"
            assert self.rate_mode == "one" or self.form == "target", "a trading rate needs the target form"
            libs = [pickle.load(open(p, "rb")) for p in paths]
            sc = libs[0]["scaler"]
            self.nInst = int(nInst)
            self.features = sorted(features)
            width = sizes(self.nInst)                             # = SIZES with 2 instruments (X9 unchanged)
            cols, i = [], 0                                       # library columns follow the sorted feature order
            for k in self.features:
                if state == "full" or k != "delta":
                    cols += list(range(i, i + width[k]))
                i += width[k]
            assert i == np.asarray(libs[0]["prototypes"]).shape[1], (i, np.asarray(libs[0]["prototypes"]).shape)
            self.kernel_features = [k for k in self.features if state == "full" or k != "delta"]
            self.feature_mean = tf.constant(np.asarray(sc.mean_)[cols], dtype=tf.float32)
            self.feature_std = tf.constant(np.asarray(sc.scale_)[cols], dtype=tf.float32)
            protos = [np.asarray(d["prototypes"])[:, cols] for d in libs]
            self.stakes = tf.constant(stakes / stakes.sum(), dtype=tf.float32)
            if metric == "learned":
                self.layers_ = [ClusteredProtoLayer(nInst=self.nInst, prototypes=p, config=config,
                                                    name=f"{name}_lib{i}") for i, p in enumerate(protos)]
            else:
                L = _residual_layer_class()
                self.layers_ = [L(self.nInst, p, config, tau, name=f"{name}_lib{i}") for i, p in enumerate(protos)]
            if init == "teacher":
                for layer, d in zip(self.layers_, libs):
                    layer.prototype_actions_unbounded.assign(inverse_softclip(layer, np.asarray(d[f"teacher_{self.form}"])))
            if self.rate_mode == "learned":
                self.rate_logit = self.add_weight(name="rate_logit", shape=(self.nInst,), trainable=True,
                                                  initializer=tf.constant_initializer(np.log(rate0 / (1.0 - rate0))))
            config.done()

        def call(self, all_features, training=False):
            x = tf.concat([all_features[k] for k in self.kernel_features], axis=-1)
            x = (x - self.feature_mean) / self.feature_std
            if len(self.layers_) == 1:
                v = self.layers_[0](x)
            else:
                p = tf.reshape(all_features[self.belief_name], [-1, 1])
                b = tf.concat([1.0 - p, p], axis=-1)                              # [B, R]
                if self.rule == "stakes":
                    c = b * self.stakes[tf.newaxis, :]
                    c = c / tf.reduce_sum(c, axis=-1, keepdims=True)
                elif self.rule == "avg":
                    c = b
                else:
                    c = tf.one_hot(tf.cast(p[:, 0] > 0.5, tf.int32), 2)
                mus = tf.stack([l(x) for l in self.layers_], axis=-1)             # [B, nInst, R]
                v = tf.reduce_sum(mus * c[:, tf.newaxis, :], axis=-1)
            if self.form == "target":
                v = v - all_features["delta"]
                if self.rate_mode == "learned":
                    v = tf.sigmoid(self.rate_logit)[tf.newaxis, :] * v
            return v, None

        @property
        def is_recurrent(self):
            return False

        @property
        def has_initial_delta(self):
            return False

        @property
        def nFeatures(self):
            return len(self.features) + (1 if len(self.layers_) > 1 else 0)

        @property
        def available_features(self):
            return list(self.features) + ([self.belief_name] if len(self.layers_) > 1 else [])

        @property
        def public_features(self):
            return self.available_features

        @property
        def num_trainable_weights(self):
            return int(np.sum([np.prod(w.shape) for w in self.trainable_weights]))

        @property
        def description(self):
            return f"CaseHedgeAgent ({self.form}, {len(self.layers_)} libraries) for {self.nInst} instruments"

    _CLS = CaseHedgeAgent
    return _CLS
