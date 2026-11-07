#!/usr/bin/env python
"""R7: HDPO's real-data benchmark (Alvo, Russo & Kanoria, arXiv:2306.11246), reimplemented in our own code from the
authors' public description and configuration (one store, lost demand; their repository is in external/hdpo, MIT
licence, used only for its data files and the pre-trained quantile forecaster's weights).

Benchmark (the authors' config `one_store_real_data_lost_demand`):
  * Corporacion Favorita weekly sales, the first 32,768 traces; train weeks 0-111, dev 88-141, test 118-171; the first
    16 weeks of each split are history, and the first 16 simulated periods are not scored;
  * lead time uniform on {4, 5, 6} (numpy seed 41), underage cost uniform on [6.3, 11.7] (seed 28), holding cost 1;
  * zero initial inventory (on hand and 5 pipeline slots); an order placed at t is on hand at t + L; sales are
    min(on hand, demand); unmet demand is lost; per-period profit = underage cost x sales - holding cost x leftover;
  * the policy sees on hand and pipeline, the past 16 weeks of demand, both costs, the lead time and days since
    Christmas.
Methods:
  * hdpo: the authors' data-driven network (26 raw inputs, 64x64 ELU, ReLU output, output bias 1), Adam lr 0.003,
    batch 8192, dev every 10 epochs, best dev model (the authors stop after 500 epochs without improvement; we stop
    after 100, capped at 1,000 epochs, for compute: see the decision log);
  * case: our interpretable case-based order-up-to policy (order = max(0, S(x) - position), S(x) an exact combination
    of the targets of K = 64 real training situations), same trainer, lr 0.01;
  * newsvendor: the published heuristic, base-stock at the critical-ratio quantile of the authors' pre-trained
    forecaster of cumulative demand over the lead time plus one week;
  * jit: the just-in-time oracle (orders exactly the demand of its arrival period; not admissible), for normalising.
Protocol: docs/decision_log.md (R7).

Usage:  python scripts/r7_favorita_benchmark.py --method hdpo --seed 0 [--max-epochs 3000] [--smoke]
        python scripts/r7_favorita_benchmark.py --method newsvendor|jit
        python scripts/r7_favorita_benchmark.py --grade
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "external" / "hdpo" / "data_files" / "favorita"
FORECASTER = ROOT / "external" / "hdpo" / "quantile_forecasters" / "1700580865.pt"
OUT = ROOT / "results" / "r7"
RAW = OUT / "raw"                                        # per-trace profits (git-ignored)
CKPT = OUT / "checkpoints"                               # resumable training state (git-ignored)
N, PAST, IGNORE, SLOTS = 32768, 16, 16, 6
SPLITS = {"train": (0, 111), "dev": (88, 141), "test": (118, 171)}
K_CASES = 64


def load() -> dict:
    D = torch.load(DATA / "weekly_sales.pt")[:N, 0, :].float()            # (N, 240)
    np.random.seed(28); u = np.random.uniform(6.3, 11.7, N)
    np.random.seed(41); L = np.random.randint(4, 7, N)
    dfc = pd.read_csv(DATA / "dates_with_info.csv")["days_from_christmas"].values.astype(np.float32)
    return {"D": D, "u": torch.tensor(u, dtype=torch.float32), "h": torch.ones(N), "L": torch.tensor(L, dtype=torch.long),
            "dfc": torch.tensor(dfc)}


def split(data: dict, name: str, idx: torch.Tensor | None = None) -> dict:
    a, b = SPLITS[name]
    out = {"D": data["D"][:, a:b], "dfc": data["dfc"][a:b], "u": data["u"], "h": data["h"], "L": data["L"]}
    if idx is not None:
        out = {k: (v[idx] if k in ("D", "u", "h", "L") else v) for k, v in out.items()}
    return out


def rollout(policy, s: dict, grad: bool = True):
    """Simulate a split; returns (mean loss over all periods, per-trace mean profit over the scored periods)."""
    D, u, h, L = s["D"], s["u"], s["h"], s["L"]
    B, T = D.shape[0], D.shape[1] - PAST
    inv = torch.zeros(B, SLOTS)
    loss = torch.zeros(())
    prof = torch.zeros(B)
    rows = torch.arange(B)
    with torch.set_grad_enabled(grad):
        for t in range(T):
            obs = {"inv": inv, "past": D[:, t:t + PAST], "u": u, "h": h, "L": L,
                   "dfc": s["dfc"][t + PAST].expand(B), "t": t, "D": D}
            q = policy(obs)
            d = D[:, t + PAST]
            on = inv[:, 0]
            sales = torch.minimum(on, d)
            left = torch.clamp(on - d, min=0)
            r = u * sales - h * left                                  # profit
            loss = loss - r.mean()
            if t >= IGNORE:
                prof = prof + r.detach()
            new = torch.cat([(left + inv[:, 1])[:, None], inv[:, 2:], torch.zeros(B, 1)], 1)
            add = torch.zeros(B, SLOTS).index_put((rows, L - 1), q, accumulate=True)
            inv = new + add
    return loss / T, prof / (T - IGNORE)


class HDPONet(nn.Module):
    """The authors' data-driven network for one store: raw inputs, 64x64 ELU, ReLU output, output bias 1."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(SLOTS + PAST + 4, 64), nn.ELU(), nn.Linear(64, 64), nn.ELU(), nn.Linear(64, 1))
        nn.init.constant_(self.net[-1].bias, 1.0)

    def forward(self, o):
        x = torch.cat([o["inv"], o["past"], o["u"][:, None], o["h"][:, None], o["dfc"][:, None], o["L"][:, None].float()], 1)
        return torch.relu(self.net(x))[:, 0]


def case_features(past, L, u, dfc):
    eps = 1e-3
    past = torch.clamp(past, min=0)                      # weekly returns (106 negative values) count as zero
    l16, l4 = past.mean(1), past[:, -4:].mean(1)
    ang = 2 * np.pi * dfc / 365.0
    return torch.stack([L.float() - 5.0, (u - 9.0) / 2.7, torch.cos(ang), torch.sin(ang), torch.log((l4 + eps) / (l16 + eps)),
                        past.std(1) / (l16 + eps), (past == 0).float().mean(1), torch.log((past[:, -1] + eps) / (l16 + eps))], 1)


class CaseOrderUpTo(nn.Module):
    """order = max(0, sum_k w_k(x) * cover_k * level_k(x) - position); w = softmax(-||W(phi(x) - phi(c_k))||^2 / tau)
    over K real training situations c_k; cover_k in weeks of demand; level_k mixes the 4- and 16-week means."""

    def __init__(self, train: dict, seed: int):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        n, Tn = train["D"].shape[0], train["D"].shape[1] - PAST
        i = torch.randint(0, n, (20000,), generator=g); t = torch.randint(0, Tn, (20000,), generator=g)
        past = torch.stack([train["D"][a, b:b + PAST] for a, b in zip(i.tolist(), t.tolist())])
        phi = case_features(past, train["L"][i], train["u"][i], train["dfc"][t + PAST])
        sd = phi.std(0) + 1e-6
        z = phi / sd
        chosen = [int(torch.randint(0, len(z), (1,), generator=g))]
        dist = ((z - z[chosen[0]]) ** 2).sum(1)
        for _ in range(K_CASES - 1):                                   # k-means++ seeding on real situations
            j = int(torch.multinomial(dist / dist.sum(), 1, generator=g))
            chosen.append(j)
            dist = torch.minimum(dist, ((z - z[j]) ** 2).sum(1))
        self.cases = {"trace": i[chosen].tolist(), "period": t[chosen].tolist()}
        self.register_buffer("C", z[chosen]); self.register_buffer("sd", sd)
        self.log_w = nn.Parameter(torch.zeros(phi.shape[1])); self.log_tau = nn.Parameter(torch.zeros(()))
        self.cover = nn.Parameter(torch.full((K_CASES,), 6.5)); self.mix = nn.Parameter(torch.zeros(K_CASES))

    def weights(self, o):
        x = case_features(o["past"], o["L"], o["u"], o["dfc"]) / self.sd
        d = (((x[:, None, :] - self.C[None]) * torch.exp(self.log_w)) ** 2).sum(-1)
        return torch.softmax(-d / torch.exp(self.log_tau), 1)

    def forward(self, o):
        w = self.weights(o)
        a = torch.sigmoid(self.mix)
        past = torch.clamp(o["past"], min=0)
        lvl = a[None] * past[:, -4:].mean(1, keepdim=True) + (1 - a[None]) * past.mean(1, keepdim=True)
        S = (w * nn.functional.softplus(self.cover)[None] * lvl).sum(1)
        return torch.relu(S - o["inv"].sum(1))


class Newsvendor(nn.Module):
    """The published newsvendor heuristic with the authors' pre-trained forecaster (128x128 ELU, 19 quantiles x lead
    times 4-6 of demand over the lead time plus one week)."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(PAST + 1, 128), nn.ELU(), nn.Linear(128, 128), nn.ELU(), nn.Linear(128, 19 * 3))
        sd = torch.load(FORECASTER, map_location="cpu")
        self.load_state_dict({k: v for k, v in sd.items() if k.startswith("net.")})
        self.qs = torch.tensor(np.round(np.arange(0.05, 1, 0.05), 2), dtype=torch.float32)
        self.pp = torch.cat([torch.zeros(1), self.qs, torch.ones(1)])

    def forward(self, o):
        x = torch.clamp(self.net(torch.cat([o["past"], o["dfc"][:, None]], 1)), min=0).reshape(-1, 19, 3)
        x = torch.gather(x, 2, (o["L"] - 4)[:, None, None].expand(-1, 19, 1))[:, :, 0]
        x = torch.cat([(2 * x[:, 0] - x[:, 1])[:, None], x, (2 * x[:, -1] - x[:, -2])[:, None]], 1)
        q = o["u"] / (o["u"] + o["h"])
        i = torch.searchsorted(self.pp, q[:, None])[:, 0]
        prev, nxt = x.gather(1, (i - 1)[:, None])[:, 0], x.gather(1, i[:, None])[:, 0]
        dp, dn = q - self.pp[i - 1], self.pp[i] - q
        S = prev + (nxt - prev) * dp / (dp + dn)
        return torch.relu(S - o["inv"].sum(1))


class JustInTime(nn.Module):
    """Oracle: orders the demand of the period in which the order arrives (not admissible)."""

    def forward(self, o):
        j = torch.clamp(o["t"] + PAST + o["L"], max=o["D"].shape[1] - 1)
        q = o["D"].gather(1, j[:, None])[:, 0]
        return torch.where(o["t"] + PAST + o["L"] < o["D"].shape[1], q, torch.zeros_like(q))


def train(model, data: dict, seed: int, lr: float, max_epochs: int, patience: int = 100, smoke: bool = False,
          ckpt: Path | None = None):
    """With ckpt, the trainer's full state (model, optimiser, best model, RNG) is saved at every dev check and a rerun
    resumes from it; the result is identical to an uninterrupted run."""
    torch.manual_seed(seed)
    tr, dev = split(data, "train"), split(data, "dev")
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_state, best_epoch = np.inf, copy.deepcopy(model.state_dict()), 0
    start, stopped, ep, t0 = 0, False, -1, time.time()
    if ckpt is not None and ckpt.exists():
        c = torch.load(ckpt, weights_only=False)
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); torch.set_rng_state(c["rng"])
        best, best_state, best_epoch, ep, stopped = c["best"], c["best_state"], c["best_epoch"], c["ep"], c["stopped"]
        start, t0 = ep + 1, t0 - c["seconds"]
        print(f"  resumed after epoch {ep}", flush=True)
    for ep in range(start, 0 if stopped else max_epochs):
        perm = torch.randperm(N)
        for b in range(0, N, 8192):
            loss, _ = rollout(model, split(data, "train", perm[b:b + 8192]))
            opt.zero_grad(); loss.backward(); opt.step()
        if ep % 10 == 0:
            with torch.no_grad():
                _, p = rollout(model, dev, grad=False)
            dev_loss = -float(p.mean())
            if dev_loss < best:
                best, best_state, best_epoch = dev_loss, copy.deepcopy(model.state_dict()), ep
            print(f"  epoch {ep}: dev profit {-dev_loss:.2f}, best {-best:.2f} at {best_epoch} ({time.time() - t0:.0f}s)",
                  flush=True)
            stopped = ep - best_epoch >= patience
            if ckpt is not None:
                ckpt.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "rng": torch.get_rng_state(),
                            "best": best, "best_state": best_state, "best_epoch": best_epoch, "ep": ep,
                            "stopped": stopped, "seconds": time.time() - t0}, ckpt.with_suffix(".tmp"))
                os.replace(ckpt.with_suffix(".tmp"), ckpt)
            if stopped:
                break
    model.load_state_dict(best_state)
    return {"best_dev_profit": -best, "epochs": ep + 1, "best_epoch": best_epoch, "seconds": time.time() - t0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["hdpo", "case", "newsvendor", "jit"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-epochs", type=int, default=1000)
    ap.add_argument("--smoke", action="store_true", help="a few epochs, dev profit only (no test data)")
    ap.add_argument("--grade", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(2)
    if args.grade:
        grade(); return
    data = load()
    info = {}
    if args.method == "hdpo":
        torch.manual_seed(args.seed); model = HDPONet()
        info = train(model, data, args.seed, 0.003, 3 if args.smoke else args.max_epochs, smoke=args.smoke,
                     ckpt=None if args.smoke else CKPT / f"hdpo_{args.seed}.pt")
    elif args.method == "case":
        model = CaseOrderUpTo(split(data, "train"), args.seed)
        info = train(model, data, args.seed, 0.01, 3 if args.smoke else args.max_epochs, smoke=args.smoke,
                     ckpt=None if args.smoke else CKPT / f"case_{args.seed}.pt")
    elif args.method == "newsvendor":
        model = Newsvendor()
    else:
        model = JustInTime()
    if args.smoke:
        with torch.no_grad():
            _, p = rollout(model, split(data, "dev"), grad=False)
        print(f"SMOKE {args.method}: dev profit per period {float(p.mean()):.2f}; {info}", flush=True)
        return
    with torch.no_grad():
        _, p_dev = rollout(model, split(data, "dev"), grad=False)
        _, p_test = rollout(model, split(data, "test"), grad=False)
    RAW.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RAW / f"{args.method}_{args.seed}.npz", test=p_test.numpy(), dev=p_dev.numpy(), **{k: np.asarray(v) for k, v in info.items()})
    print(f"{args.method} seed {args.seed}: dev {float(p_dev.mean()):.2f}, test {float(p_test.mean()):.2f} per period; {info}", flush=True)


def grade() -> None:
    runs = {}
    for f in sorted(RAW.glob("*.npz")):
        m, s = f.stem.rsplit("_", 1)
        runs.setdefault(m, []).append(np.load(f))
    avg = {m: {k: np.mean([r[k] for r in v], 0) for k in ("dev", "test")} for m, v in runs.items()}
    jit = avg.get("jit")
    rows = []
    for m, a in avg.items():
        rows.append({"method": m, "seeds": len(runs[m]), "dev_profit": a["dev"].mean(), "test_profit": a["test"].mean(),
                     "dev_pct_jit": a["dev"].mean() / jit["dev"].mean() if jit else np.nan,
                     "test_pct_jit": a["test"].mean() / jit["test"].mean() if jit else np.nan})
    tab = pd.DataFrame(rows).sort_values("test_profit", ascending=False)
    lines = ["# R7: HDPO's Favorita benchmark (reimplemented), test weeks 134-170 (scored 150-170)", "", "```",
             tab.round(4).to_string(index=False), "```", ""]
    rng = np.random.default_rng(20261107)
    if "case" in avg and "hdpo" in avg:
        n = len(avg["case"]["test"])
        idx = rng.integers(0, n, (2000, n))
        for base in [m for m in ("hdpo", "newsvendor") if m in avg]:
            dlt = avg["case"]["test"] - avg[base]["test"]
            bs = dlt[idx].mean(1) / avg[base]["test"].mean()
            lines.append(f"- case vs {base}: {dlt.mean() / avg[base]['test'].mean():+.2%} of {base}'s test profit "
                         f"[{np.quantile(bs, 0.025):+.2%}, {np.quantile(bs, 0.975):+.2%}]")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    tab.to_csv(OUT / "summary.csv", index=False)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
