#!/usr/bin/env python
"""R7: HDPO's real-data benchmark (Alvo, Russo & Kanoria, arXiv:2306.11246): Corporacion Favorita weekly sales, one
store, lost demand, lead times of 4-6 weeks, holding cost 1, underage cost 9 x U(0.7, 1.3); 32,768 traces; the
authors' train/dev/test periods. An interpretable case-based order-up-to policy is trained by the same procedure
(differentiable simulation, the authors' trainer and early stopping) and compared with HDPO's network and the
published newsvendor heuristics, all run with the authors' code and data (external/hdpo, MIT licence; not committed).

The case-based policy: order = max(0, S(x) - inventory position), where the order-up-to level
    S(x) = sum_k w_k(x) * cover_k * level_k(x),    w(x) = softmax_k(-||D (phi(x) - phi(c_k))||^2 / tau),
is an exact combination of the targets of K real training situations c_k (chosen by k-means++ seeding and fixed);
cover_k is in weeks of demand, level_k mixes the last 4 and 16 weeks' mean demand, and phi holds scale-free features
(lead time, underage cost, season, trend, variability, share of zero weeks, last week).
Protocol: docs/decision_log.md (R7).

Usage:  python scripts/r7_hdpo_favorita.py --method hdpo --seed 0
        python scripts/r7_hdpo_favorita.py --method case --seed 0
        python scripts/r7_hdpo_favorita.py --method quantile_nv|transformed_nv|fixed_quantile|just_in_time
        python scripts/r7_hdpo_favorita.py --grade
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HDPO = ROOT / "external" / "hdpo"
OUT = ROOT / "results" / "r7"
RAW = OUT / "raw"                                   # per-trace profits (git-ignored)
SETTING = "one_store_real_data_lost_demand"
K_CASES = 64
CASE_LR = 0.01


def load_hdpo():
    os.chdir(HDPO)                                  # the authors' code uses paths relative to its folder
    sys.path.insert(0, str(HDPO))
    import trainer as T                             # noqa: E402  (the authors' module; star-imports torch etc.)
    return T


def build(T, seed: int):
    import yaml
    torch = T.torch
    with open(f"config_files/settings/{SETTING}.yml") as f:
        cfg = yaml.safe_load(f)
    obs_params = T.DefaultDict(lambda: None, cfg["observation_params"])
    sc = T.Scenario(periods=None, problem_params=cfg["problem_params"], store_params=cfg["store_params"],
                    warehouse_params=cfg["warehouse_params"], echelon_params=cfg["echelon_params"],
                    num_samples=cfg["params_by_dataset"]["train"]["n_samples"], observation_params=obs_params,
                    seeds=cfg["seeds"])
    sp = cfg["sample_data_params"]
    tr, dev, te = T.DatasetCreator().create_datasets(sc, split=True, by_period=True,
                                                     periods_for_split=[sp[k] for k in ("train_periods", "dev_periods", "test_periods")])
    torch.manual_seed(seed)
    pbd = cfg["params_by_dataset"]
    loaders = {"train": T.DataLoader(tr, batch_size=pbd["train"]["batch_size"], shuffle=True),
               "dev": T.DataLoader(dev, batch_size=pbd["dev"]["batch_size"], shuffle=False),
               "test": T.DataLoader(te, batch_size=pbd["test"]["batch_size"], shuffle=False)}
    return cfg, obs_params, sc, (tr, dev, te), loaders


def make_case_policy(T, train_ds, obs_params, seed: int):
    torch, nn = T.torch, T.nn
    shift = obs_params["demand"]["period_shift"]
    past = obs_params["demand"]["past_periods"]

    def features(pd, lt, u, dfc):
        """pd (B, past) past demands; lt, u, dfc (B,). Scale-free features."""
        eps = 1e-3
        l16 = pd.mean(1)
        l4 = pd[:, -4:].mean(1)
        ang = 2 * torch.pi * dfc / 365.0
        return torch.stack([lt - 5.0, (u - 9.0) / 2.7, torch.cos(ang), torch.sin(ang),
                            torch.log((l4 + eps) / (l16 + eps)), pd.std(1) / (l16 + eps), (pd == 0).float().mean(1),
                            torch.log((pd[:, -1] + eps) / (l16 + eps))], 1)

    # real training situations: (trace, simulation period) pairs with a full history, then k-means++ seeding
    d = train_ds.data
    g = torch.Generator().manual_seed(seed)
    n, Tn = d["demands"].shape[0], d["demands"].shape[2] - shift
    i = torch.randint(0, n, (20000,), generator=g)
    t = torch.randint(0, Tn, (20000,), generator=g)
    pd = torch.stack([d["demands"][a, 0, b + shift - past:b + shift] for a, b in zip(i.tolist(), t.tolist())])
    flat = lambda k, idx: d[k].reshape(n, -1)[idx, 0] if d[k].dim() > 1 else d[k][idx]
    dfc = torch.stack([d["days_from_christmas"][a, 0, min(b + shift, d["days_from_christmas"].shape[2] - 1)] for a, b in zip(i.tolist(), t.tolist())])
    phi = features(pd.float(), flat("lead_times", i).float(), flat("underage_costs", i).float(), dfc.float())
    sd = phi.std(0) + 1e-6
    z = phi / sd
    chosen = [int(torch.randint(0, len(z), (1,), generator=g))]
    dist = ((z - z[chosen[0]]) ** 2).sum(1)
    for _ in range(K_CASES - 1):
        j = int(torch.multinomial(dist / dist.sum(), 1, generator=g))
        chosen.append(j)
        dist = torch.minimum(dist, ((z - z[j]) ** 2).sum(1))
    cases = {"trace": i[chosen].tolist(), "period": t[chosen].tolist(), "phi": phi[chosen]}

    class CaseOrderUpTo(nn.Module):
        def __init__(self):
            super().__init__()
            self.trainable = True
            self.gradient_clipping_norm_value = None
            self.register_buffer("C", cases["phi"] / sd)
            self.register_buffer("sd", sd)
            self.log_w = nn.Parameter(torch.zeros(phi.shape[1]))         # feature weights of the metric
            self.log_tau = nn.Parameter(torch.zeros(()))
            self.cover = nn.Parameter(torch.full((K_CASES,), 6.5))       # weeks of demand (softplus)
            self.mix = nn.Parameter(torch.zeros(K_CASES))                  # weight of the 4-week level (sigmoid)

        def weights(self, obs):
            B = obs["past_demands"].shape[0]
            pdo = obs["past_demands"][:, 0, :]
            x = features(pdo, obs["lead_times"].reshape(B, -1)[:, 0].float(), obs["underage_costs"].reshape(B, -1)[:, 0],
                         obs["days_from_christmas"].reshape(B, -1)[:, 0].float()) / self.sd
            dd = (((x[:, None, :] - self.C[None]) * torch.exp(self.log_w)) ** 2).sum(-1)
            return torch.softmax(-dd / torch.exp(self.log_tau), 1), pdo

        def forward(self, obs):
            w, pdo = self.weights(obs)
            a = torch.sigmoid(self.mix)
            lvl = a[None] * pdo[:, -4:].mean(1, keepdim=True) + (1 - a[None]) * pdo.mean(1, keepdim=True)   # (B, K)
            S = (w * nn.functional.softplus(self.cover)[None] * lvl).sum(1)
            ip = obs["store_inventories"][:, 0, :].sum(1)
            return {"stores": torch.relu(S - ip)[:, None, None]}

    return CaseOrderUpTo(), cases


def per_trace_profit(T, model, loader, cfg, obs_params):
    """Average per-period profit of every test trace over the reported periods (the authors' 'loss to report')."""
    torch = T.torch
    sim = T.Simulator(device="cpu")
    pbd = cfg["params_by_dataset"]["test"]
    out = []
    with torch.no_grad():
        for batch in loader:
            obs, _ = sim.reset(pbd["periods"], cfg["problem_params"], batch, obs_params)
            tot = torch.zeros(len(batch["demands"]))
            for t in range(pbd["periods"]):
                o = {k: v for k, v in obs.items()}
                o["internal_data"] = sim._internal_data
                obs, reward, done, _, _ = sim.step(model(o))
                if t >= pbd["ignore_periods"]:
                    tot += reward.reshape(len(tot), -1).sum(1)
                if done:
                    break
            out.append(-tot / (pbd["periods"] - pbd["ignore_periods"]))   # rewards are negative profits
    return torch.cat(out).numpy()


def run(method: str, seed: int, epochs: int | None) -> None:
    import numpy as np
    import yaml
    T = load_hdpo()
    torch = T.torch
    cfg, obs_params, sc, (tr, dev, te), loaders = build(T, seed)
    hp_name = {"hdpo": "data_driven_net", "case": "data_driven_net"}.get(method, method)
    with open(f"config_files/policies_and_hyperparams/{hp_name}.yml") as f:
        hp = yaml.safe_load(f)
    torch.manual_seed(seed)
    extra = {}
    if method == "case":
        model, cases = make_case_policy(T, tr, obs_params, seed)
        lr = CASE_LR
        extra = {"cases_trace": cases["trace"], "cases_period": cases["period"]}
    else:
        model = T.NeuralNetworkCreator().create_neural_network(sc, hp["nn_params"], device="cpu")
        lr = hp["optimizer_params"]["learning_rate"]
    tp = dict(hp["trainer_params"])
    tp.update({"save_model": False, "print_results_every_n_epochs": 50, "base_dir": "saved_models",
               "save_model_folders": ["r7"], "save_model_filename": f"{method}_{seed}"})
    trainer = T.Trainer(device="cpu")
    t0 = time.time()
    if model.trainable:
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        trainer.train(epochs or tp["epochs"], T.PolicyLoss(), T.Simulator(device="cpu"), model, loaders, opt,
                      cfg["problem_params"], obs_params, cfg["params_by_dataset"], tp)
        if trainer.best_performance_data["model_params_to_save"] is not None:
            model.load_state_dict(trainer.best_performance_data["model_params_to_save"])
    prof = per_trace_profit(T, model, loaders["test"], cfg, obs_params)
    RAW.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RAW / f"{method}_{seed}.npz", profit=prof, dev_loss=trainer.best_performance_data["dev_loss"],
                        epochs=len(trainer.all_train_losses), seconds=time.time() - t0, **extra)
    print(f"{method} seed {seed}: test profit per period {prof.mean():.3f}; best dev loss "
          f"{trainer.best_performance_data['dev_loss']}; {len(trainer.all_train_losses)} epochs; {time.time() - t0:.0f}s", flush=True)


def grade() -> None:
    import numpy as np
    import pandas as pd
    runs = {}
    for f in sorted(RAW.glob("*.npz")):
        m, s = f.stem.rsplit("_", 1)
        runs.setdefault(m, []).append(np.load(f)["profit"])
    avg = {m: np.mean(v, 0) for m, v in runs.items()}       # seed-averaged per-trace profit
    jit = avg.get("just_in_time")
    rows = []
    for m, p in avg.items():
        rows.append({"method": m, "seeds": len(runs[m]), "profit": p.mean(),
                     "pct_of_jit": p.mean() / jit.mean() if jit is not None else np.nan})
    tab = pd.DataFrame(rows).sort_values("profit", ascending=False)
    lines = ["# R7: HDPO's Favorita benchmark (one store, lost demand, test periods)", "", "```", tab.round(4).to_string(index=False), "```"]
    rng = np.random.default_rng(20261107)
    if "case" in avg and "hdpo" in avg:
        n = len(avg["case"])
        idx = rng.integers(0, n, (2000, n))
        for base in [m for m in ("hdpo", "transformed_nv", "fixed_quantile", "quantile_nv") if m in avg]:
            d = avg["case"] - avg[base]
            bs = d[idx].mean(1) / avg[base].mean()
            lines.append(f"- case vs {base}: {d.mean() / avg[base].mean():+.2%} of {base}'s profit "
                         f"[{np.quantile(bs, 0.025):+.2%}, {np.quantile(bs, 0.975):+.2%}]")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["hdpo", "case", "quantile_nv", "transformed_nv", "fixed_quantile", "just_in_time"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None, help="cap on epochs (default: the authors' config)")
    ap.add_argument("--grade", action="store_true")
    args = ap.parse_args()
    if args.grade:
        grade()
        return
    run(args.method, args.seed, args.epochs)


if __name__ == "__main__":
    main()
