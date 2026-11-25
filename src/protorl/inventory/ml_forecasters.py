"""Machine-learning baselines for the censored newsvendor (plan S6) and regimes on top of a forecaster (S7), in R12's
closed loop: after the same uncensored 60-day burn-in, each method orders, then sees only min(demand, order) and the
stockout flag, and refits every 28 days on its own observed history (nothing after the day it orders for). Demand is
in R12's scaled units (each series divided by its burn-in mean). Unlike our method, which fits each series alone,
these models pool every series of a panel, as forecasting practice does.

  LGBMForecaster    LightGBM on lags of observed sales (1-7, 14, 21, 28), their stockout flags (1-7), 7- and 28-day
                    means and the weekday; a censored pinball loss at the critical ratio: an observation censored at y
                    says only that demand is at least y, so it penalises orders below y and is silent above; constant
                    hessian; the initial score is the empirical quantile
  DeepARForecaster  an LSTM over 56 days of (log1p observed sales, stockout flag, weekday) giving a Gaussian on
                    log1p(demand) for the next day, trained by the censored likelihood (the survival term on stockout
                    days); warm-started at each refit
  ChronosForecaster a pretrained forecaster (Chronos, amazon/chronos-t5-small) used zero-shot on the observed sales:
                    100 sample paths one day ahead; the order is their quantile at the critical ratio
"""
from __future__ import annotations

import math

import numpy as np

LAGS = (1, 2, 3, 4, 5, 6, 7, 14, 21, 28)


class History:
    """Observed sales, stockout flags and weekdays of every series, filled day by day."""

    def __init__(self, series: list[dict], burn: int):
        self.L = np.array([len(s["x"]) for s in series])
        self.T = int(self.L.max())
        S = len(series)
        self.y = np.full((S, self.T), np.nan)
        self.c = np.zeros((S, self.T), bool)
        self.w = np.zeros((S, self.T), int)
        for i, s in enumerate(series):
            self.w[i, :self.L[i]] = s["wday"]
            self.y[i, :burn] = s["x"][:burn]


# ----------------------------------------------------------------------------------------------- LightGBM
def lgbm_features(h: History, rows_i: np.ndarray, rows_t: np.ndarray) -> np.ndarray:
    """Features for predicting day t of series i from days before t."""
    y, c = h.y, h.c
    F = [np.nan_to_num(y[rows_i, rows_t - k], nan=0.0) for k in LAGS]
    F += [c[rows_i, rows_t - k].astype(float) for k in range(1, 8)]
    for win in (7, 28):
        idx = rows_t[:, None] - np.arange(1, win + 1)[None]
        F.append(np.nanmean(y[rows_i[:, None], idx], axis=1))
    F.append(h.w[rows_i, rows_t].astype(float))
    return np.column_stack(F)


class LGBMForecaster:
    def __init__(self, tau: float, num_leaves: int = 31, min_data: int = 100, rounds: int = 150, lr: float = 0.05,
                 seed: int = 0):
        self.tau, self.p, self.rounds, self.seed = tau, {"num_leaves": num_leaves, "min_data_in_leaf": min_data,
                                                        "learning_rate": lr}, rounds, seed
        self.model, self.init = None, 0.0

    def fit(self, h: History, t: int) -> None:
        import lightgbm as lgb
        ii, tt = np.nonzero(np.isfinite(h.y[:, 28:t]))
        tt = tt + 28
        X = lgbm_features(h, ii, tt)
        yv, cv = h.y[ii, tt], h.c[ii, tt]
        tau = self.tau
        self.init = float(np.quantile(yv, tau))

        def obj(preds, data):
            q = preds
            g = np.where(cv, np.where(q < yv, -tau, 0.0), np.where(yv > q, -tau, 1.0 - tau))
            return g, np.ones_like(g)
        ds = lgb.Dataset(X, label=yv, init_score=np.full(len(yv), self.init), free_raw_data=False)
        params = {**self.p, "objective": obj, "verbosity": -1, "num_threads": 1, "seed": self.seed,
                  "bagging_seed": self.seed, "feature_fraction_seed": self.seed, "deterministic": True}
        self.model = lgb.train(params, ds, num_boost_round=self.rounds)

    def predict(self, h: History, t: int, live: np.ndarray, tau: float | None = None) -> np.ndarray:
        assert tau is None or tau == self.tau, "a LightGBM model predicts the quantile it was trained for"
        X = lgbm_features(h, live, np.full(len(live), t))
        return self.model.predict(X, raw_score=True) + self.init


# ----------------------------------------------------------------------------------------------- DeepAR-style
class DeepARForecaster:
    CTX = 56

    def __init__(self, tau: float, hidden: int = 40, first_steps: int = 1500, refit_steps: int = 300, batch: int = 256,
                 seed: int = 0):
        import torch
        from torch import nn
        from ..utils.device import train_device
        self.tau, self.first, self.steps, self.batch = tau, first_steps, refit_steps, batch
        self.dev = train_device()
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.lstm = nn.LSTM(1 + 1 + 7, hidden, num_layers=2, batch_first=True).to(self.dev)
        self.head = nn.Linear(hidden, 2).to(self.dev)
        self.opt = torch.optim.Adam(list(self.lstm.parameters()) + list(self.head.parameters()), lr=1e-3)
        self.fitted = False

    def _inputs(self, h: History, ii: np.ndarray, tt: np.ndarray):
        import torch
        idx = tt[:, None] - np.arange(self.CTX, 0, -1)[None]                      # days t-CTX .. t-1
        y = np.log1p(np.nan_to_num(h.y[ii[:, None], idx], nan=0.0))
        c = h.c[ii[:, None], idx].astype(float)
        wd = np.eye(7)[h.w[ii[:, None], idx]]
        x = np.concatenate([y[..., None], c[..., None], wd], -1)
        return torch.as_tensor(x, dtype=torch.float32, device=self.dev)

    def _dist(self, x):
        out, _ = self.lstm(x)
        mu, ls = self.head(out[:, -1]).unbind(-1)
        return mu, ls.clamp(-5, 3).exp()

    def fit(self, h: History, t: int) -> None:
        import torch
        ii, tt = np.nonzero(np.isfinite(h.y[:, self.CTX:t]))
        tt = tt + self.CTX
        for _ in range(self.steps if self.fitted else self.first):
            k = self.rng.integers(0, len(ii), self.batch)
            mu, sd = self._dist(self._inputs(h, ii[k], tt[k]))
            yv = torch.as_tensor(np.log1p(h.y[ii[k], tt[k]]), dtype=torch.float32, device=self.dev)
            cv = torch.as_tensor(h.c[ii[k], tt[k]], device=self.dev)
            z = (yv - mu) / sd
            ll = torch.where(cv, torch.special.log_ndtr(-z), -0.5 * z ** 2 - torch.log(sd) - 0.5 * math.log(2 * math.pi))
            loss = -ll.mean()
            self.opt.zero_grad(); loss.backward(); self.opt.step()
        self.fitted = True

    def predict(self, h: History, t: int, live: np.ndarray, tau: float | None = None) -> np.ndarray:
        import torch
        from scipy.stats import norm
        with torch.no_grad():
            mu, sd = self._dist(self._inputs(h, live, np.full(len(live), t)))
        return np.expm1((mu + sd * float(norm.ppf(self.tau if tau is None else tau))).cpu().numpy())


# ----------------------------------------------------------------------------------------------- Chronos
class ChronosForecaster:
    def __init__(self, tau: float, context: int = 512, samples: int = 100, model: str = "amazon/chronos-t5-small",
                 seed: int = 0):
        import torch
        from chronos import ChronosPipeline
        from ..utils.device import train_device
        self.tau, self.context, self.samples = tau, context, samples
        self.pipe = ChronosPipeline.from_pretrained(model, device_map=str(train_device()), torch_dtype=torch.float32)
        torch.manual_seed(seed)

    def fit(self, h: History, t: int) -> None:
        pass                                                                     # zero-shot

    def predict(self, h: History, t: int, live: np.ndarray, tau: float | None = None) -> np.ndarray:
        import torch
        tau = self.tau if tau is None else tau
        lo = max(0, t - self.context)
        ctx = [torch.as_tensor(np.nan_to_num(h.y[i, lo:t], nan=0.0), dtype=torch.float32) for i in live]
        chunk = max(1, 800 // self.samples)                   # series per call: bounded GPU memory (the cache grows
        out = []                                              # with series x samples x context)
        for j in range(0, len(ctx), chunk):
            part = ctx[j:j + chunk]
            try:                                              # sample paths (chronos-forecasting 1.x and 2.x)
                smp = self.pipe.predict(part, prediction_length=1, num_samples=self.samples)
                smp = torch.as_tensor(smp)[:, :, 0].float().cpu().numpy()
                out.append(np.quantile(smp, tau, axis=1))
            except TypeError:                                 # releases that only return quantiles
                qs, _ = self.pipe.predict_quantiles(part, prediction_length=1, quantile_levels=[tau])
                out.append(torch.as_tensor(qs)[:, 0, 0].float().cpu().numpy())
        return np.concatenate(out)


# ----------------------------------------------------------------------------------------------- the closed loop
def simulate(series: list[dict], forecaster, burn: int = 60, refit: int = 28, log=None) -> list[np.ndarray]:
    """R12's equal-information loop for a pooled forecaster: order paths (NaN during the burn-in)."""
    h = History(series, burn)
    q = [np.full(len(s["x"]), np.nan) for s in series]
    X = [np.asarray(s["x"], float) for s in series]
    for t in range(burn, h.T):
        if (t - burn) % refit == 0:
            forecaster.fit(h, t)
            if log:
                log(f"    refit at day {t}")
        live = np.nonzero(h.L > t)[0]
        qt = np.maximum(np.asarray(forecaster.predict(h, t, live), float), 0.0)
        for j, i in enumerate(live):
            q[i][t] = qt[j]
            d = X[i][t]
            h.y[i, t], h.c[i, t] = min(d, qt[j]), d >= qt[j]
    return q


def simulate_regimes(series: list[dict], level, K: int, cr: float, burn: int = 60, refit: int = 28,
                     n_starts: int = 3, seed: int = 0) -> list[np.ndarray]:
    """S7: our regime machinery on top of a forecaster. The forecaster's median is the level; a K-regime Gaussian HMM
    on the log deviations from it (censored on stockout days, refitted every 28 days with R9's batched EM) gives the
    belief; each regime's case library holds its past deviations; the order is the level times exp of the critical-
    ratio Kaplan-Meier quantile of the belief-weighted mixture of the libraries (the stakes rule, as R9's v2)."""
    import r5_newsvendor_benchmark as R
    from r5b_censored import km_quantile
    from r9_online_offsets import _logpdf, _logsf
    h = History(series, burn)
    S = len(series)
    q = [np.full(len(s["x"]), np.nan) for s in series]
    X = [np.asarray(s["x"], float) for s in series]
    dev = np.full((S, h.T), np.nan)
    base = np.full((S, h.T), np.nan)
    for t in range(burn, h.T):
        if (t - burn) % refit == 0:
            level.fit(h, t)
            if t > burn + 7:
                D = np.nan_to_num(dev[:, burn:t])
                M = np.isfinite(dev[:, burn:t]) & ~h.c[:, burn:t]
                mu, var, A, gam = R.fit_ghmm_batch(D, M, K, n_starts, seed)
                sd = np.sqrt(var)
                lab = gam.argmax(2)
                Bf = np.full((S, K), 1.0 / K)
                for u in range(t - burn):
                    if u:
                        Bf = np.einsum("sk,skj->sj", Bf, A)
                    x_ = D[:, u:u + 1]
                    lk = np.where(h.c[:, burn + u:burn + u + 1], _logsf(x_, mu, sd), _logpdf(x_, mu, sd))
                    lk = np.where(np.isfinite(dev[:, burn + u:burn + u + 1]), lk, 0.0)
                    Bf = Bf * np.exp(lk - lk.max(1, keepdims=True)); Bf /= Bf.sum(1, keepdims=True)
                model = (mu, sd, A, lab, Bf)
            else:
                model = None
        live = np.nonzero(h.L > t)[0]
        lv = np.maximum(np.asarray(level.predict(h, t, live, tau=0.5), float), 0.0)
        for j, i in enumerate(live):
            b0 = math.log1p(lv[j])
            base[i, t] = b0
            if model is None:
                dq = 0.0
                qt = max(0.0, lv[j])
            else:
                mu, sd, A, lab, Bf = model
                bp = Bf[i] @ A[i]
                n_hist = lab.shape[1]
                dv, cf = dev[i, burn:burn + n_hist], h.c[i, burn:burn + n_hist]
                ok = np.isfinite(dv)
                libs = [(dv[ok & (lab[i] == k)], cf[ok & (lab[i] == k)]) for k in range(K)]
                vals = np.concatenate([v for v, _ in libs if len(v)]) if any(len(v) for v, _ in libs) else np.zeros(1)
                cfs = np.concatenate([c for v, c in libs if len(v)]).astype(int) if any(len(v) for v, _ in libs) else np.zeros(1, int)
                wts = np.concatenate([np.full(len(v), bp[k] / len(v)) for k, (v, _) in enumerate(libs) if len(v)]) \
                    if any(len(v) for v, _ in libs) else np.ones(1)
                dq = km_quantile(vals, cfs, cr, wts / wts.sum())
                dq = dq if np.isfinite(dq) else float(vals.max()) + 0.1
                qt = max(0.0, float(np.expm1(b0 + dq)))
            q[i][t] = qt
            d = X[i][t]
            h.y[i, t], h.c[i, t] = min(d, qt), d >= qt
            dev[i, t] = math.log1p(h.y[i, t]) - b0
            if model is not None:                      # filter the belief forward with today's deviation
                mu, sd, A, lab, Bf = model
                bp = Bf[i] @ A[i]
                lk = _logsf(dev[i, t], mu[i], sd[i]) if h.c[i, t] else _logpdf(dev[i, t], mu[i], sd[i])
                b = bp * np.exp(lk - lk.max()); Bf[i] = b / b.sum()
    return q
