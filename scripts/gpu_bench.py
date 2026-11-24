#!/usr/bin/env python
"""How much a GPU speeds up our training, and how many jobs should share one (cluster planning; S9 records it).

Measures the time per update of the networks our learners train (environments and filters stay on the CPU and are
not timed here; on the laptop an Ant-v5 step takes about 0.28 ms and HalfCheetah-v5 0.06 ms, against about 3.8 ms for
a TD3 update on one CPU thread, so the updates dominate):
  td3      td3_vec's update: twin critics and actor, 256 hidden, batch 256, Ant's input sizes (27 + 4 belief, 8 torques)
  rtd3     the recurrent TD3 update: 32 windows of 64 steps after a 64-step burn-in, GRU 128 (rtd3.py's defaults)
  varibad  the VariBAD-style update: rtd3's sequences plus the windowed decoder (varibad_td3.py, window 16)
on the CPU (one thread) and on the visible GPU, then with k = 1, 2, 4, 8 copies of the td3 update sharing the GPU, as
separate processes (the way the runner packs jobs): aggregate updates per second.

Usage:  CUDA_VISIBLE_DEVICES=<uuid> python scripts/gpu_bench.py [--quick] [--out results/s9/gpu_bench_<host>.json]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import multiprocessing as mp
import socket
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch


def td3_update_fn(dev: torch.device, d: int = 31, A: int = 8, hidden: int = 256, batch: int = 256):
    import copy
    from protorl.agents.td3_vec import Critic, MLPPolicy
    from protorl.utils.device import soft_update
    critic, actor = Critic(d, A, hidden).to(dev), MLPPolicy(d, A, 1.0).to(dev)
    ct, at = copy.deepcopy(critic), copy.deepcopy(actor)
    oa, oc = torch.optim.Adam(actor.parameters(), 3e-4), torch.optim.Adam(critic.parameters(), 3e-4)
    N = 100_000
    O, Aa = np.random.randn(N, d).astype(np.float32), np.random.randn(N, A).astype(np.float32)
    C, O2 = np.random.randn(N).astype(np.float32), np.random.randn(N, d).astype(np.float32)
    rng = np.random.default_rng(0)
    state = {"n": 0}

    def update():
        idx = rng.integers(0, N, batch)
        o, aa = torch.as_tensor(O[idx], device=dev), torch.as_tensor(Aa[idx], device=dev)
        r, o2 = -torch.as_tensor(C[idx], device=dev), torch.as_tensor(O2[idx], device=dev)
        with torch.no_grad():
            noise = (torch.randn_like(aa) * 0.2).clamp(-0.5, 0.5)
            a2 = (at(o2) + noise).clamp(-1, 1)
            q1t, q2t = ct(o2, a2)
            y = r + 0.99 * torch.minimum(q1t, q2t)
        q1, q2 = critic(o, aa)
        lc = ((q1 - y) ** 2).mean() + ((q2 - y) ** 2).mean()
        oc.zero_grad(); lc.backward(); oc.step()
        state["n"] += 1
        if state["n"] % 2 == 0:
            la = -critic(o, actor(o))[0].mean()
            oa.zero_grad(); la.backward(); oa.step()
            with torch.no_grad():
                soft_update(actor, at, 0.005, dev)
                soft_update(critic, ct, 0.005, dev)
    return update


def rec_update_fn(dev: torch.device, kind: str, d: int = 17 + 2, A: int = 6):
    """One recurrent update on random sequences, through the trainers' own modules and losses."""
    import copy
    from protorl.agents.rtd3 import RecActor, RecCritic, states
    from protorl.agents.varibad_td3 import BeliefCritic, BeliefEncoder, VariBADActor, gauss_kl
    from protorl.utils.device import soft_update
    B, L, K, H, hid = 32, 64, 64, 128, 256
    mean, std = np.zeros(d), np.ones(d)
    g = torch.Generator().manual_seed(0)
    mk = lambda *s: torch.randn(*s, generator=g).to(dev)
    Xb, Ab, Xm, Ap, Am, Cm = mk(B, K, d), mk(B, K, A), mk(B, L + 1, d), mk(B, L + 1, A), mk(B, L, A), mk(B, L)
    lens = torch.full((B,), K, dtype=torch.int64, device=dev)
    if kind == "rtd3":
        actor, critic = RecActor(d, A, 1.0, hid, H, mean, std).to(dev), RecCritic(d, A, hid, H, mean, std).to(dev)
        at, ct = copy.deepcopy(actor), copy.deepcopy(critic)
        oa, oc = torch.optim.Adam(actor.parameters(), 3e-4), torch.optim.Adam(critic.parameters(), 3e-4)

        def update():
            with torch.no_grad():
                Ht, Hat = states(ct.enc, Xb, Ab, lens, Xm, Ap), states(at.enc, Xb, Ab, lens, Xm, Ap)
                a2 = at.act(Hat[:, 1:], Xm[:, 1:])
                q1t, q2t = ct.q(Ht[:, 1:], Xm[:, 1:], a2)
                y = -Cm + 0.99 * torch.minimum(q1t, q2t)
            Hc = states(critic.enc, Xb, Ab, lens, Xm, Ap)
            q1, q2 = critic.q(Hc[:, :-1], Xm[:, :-1], Am)
            lc = ((q1 - y) ** 2).mean() + ((q2 - y) ** 2).mean()
            oc.zero_grad(); lc.backward(); oc.step()
            Ha = states(actor.enc, Xb, Ab, lens, Xm, Ap)
            la = -critic.q(Hc[:, :-1].detach(), Xm[:, :-1], actor.act(Ha[:, :-1], Xm[:, :-1]))[0].mean()
            oa.zero_grad(); la.backward(); oa.step()
            with torch.no_grad():
                soft_update(actor, at, 0.005, dev)
                soft_update(critic, ct, 0.005, dev)
        return update
    n_obs, lat, w = d - 2, 5, 16
    belief = BeliefEncoder(d, A, H, lat, mean, std)
    actor, critic = VariBADActor(belief, n_obs, A, 1.0, hid).to(dev), BeliefCritic(n_obs, lat, A, hid).to(dev)
    dec = torch.nn.Sequential(torch.nn.Linear(n_obs + A + 1 + lat, 64), torch.nn.ReLU(), torch.nn.Linear(64, 64),
                              torch.nn.ReLU(), torch.nn.Linear(64, 1)).to(dev)
    at, ct = copy.deepcopy(actor), copy.deepcopy(critic)
    oa, oc = torch.optim.Adam(actor.head.parameters(), 3e-4), torch.optim.Adam(critic.parameters(), 3e-4)
    ov = torch.optim.Adam(list(belief.parameters()) + list(dec.parameters()), 1e-3)
    idx = torch.arange(L)
    band = ((idx[:, None] - idx[None]).abs() <= w).float().to(dev)

    def update():
        mu, lv, mu_p, lv_p = actor.belief.window(Xb, Ab, lens, Xm, Ap)
        mz = mu[:, :L] + torch.randn_like(mu[:, :L]) * (0.5 * lv[:, :L]).exp()
        inp = torch.cat([actor.obs_part(Xm[:, :L]), Am, Xm[:, 1:, -2:-1]], -1)
        pair = torch.cat([inp[:, None].expand(B, L, L, inp.shape[-1]), mz[:, :, None].expand(B, L, L, lat)], -1)
        rec = (0.5 * (dec(pair).squeeze(-1) - Xm[:, 1:, -1][:, None]) ** 2 * band).sum(-1)
        kl = gauss_kl(mu[:, :L], lv[:, :L], torch.cat([mu_p[:, None], mu[:, :L - 1]], 1),
                      torch.cat([lv_p[:, None], lv[:, :L - 1]], 1))
        lvae = (rec + kl).mean()
        ov.zero_grad(); lvae.backward(); ov.step()
        mu_d, lv_d = mu.detach(), lv.detach()
        o_all = actor.obs_part(Xm)
        with torch.no_grad():
            a2 = at.act(Xm[:, 1:], mu_d[:, 1:], lv_d[:, 1:])
            q1t, q2t = ct(o_all[:, 1:], mu_d[:, 1:], lv_d[:, 1:], a2)
            y = -Cm + 0.99 * torch.minimum(q1t, q2t)
        q1, q2 = critic(o_all[:, :-1], mu_d[:, :-1], lv_d[:, :-1], Am)
        lc = ((q1 - y) ** 2).mean() + ((q2 - y) ** 2).mean()
        oc.zero_grad(); lc.backward(); oc.step()
        la = -critic(o_all[:, :-1], mu_d[:, :-1], lv_d[:, :-1], actor.act(Xm[:, :-1], mu_d[:, :-1], lv_d[:, :-1]))[0].mean()
        oa.zero_grad(); la.backward(); oa.step()
        with torch.no_grad():
            soft_update(actor, at, 0.005, dev)
            soft_update(critic, ct, 0.005, dev)
    return update


def timed(update, dev: torch.device, n: int) -> float:
    """Seconds per update (after a warm-up)."""
    for _ in range(max(3, n // 10)):
        update()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        update()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n


def _worker(args):
    dev_name, n, q = args
    torch.set_num_threads(1)
    dev = torch.device(dev_name)
    q.put(1.0 / timed(td3_update_fn(dev), dev, n))


def shared_gpu(k: int, n: int) -> float:
    """Aggregate td3 updates per second with k processes on the one visible GPU."""
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    ps = [ctx.Process(target=_worker, args=(("cuda", n, q),)) for _ in range(k)]
    for p in ps:
        p.start()
    rates = [q.get() for _ in ps]
    for p in ps:
        p.join()
    return float(sum(rates))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.set_num_threads(1)
    n_fast, n_rec = (200, 10) if args.quick else (1000, 50)
    devs = [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])
    res = {"host": socket.gethostname(), "torch": torch.__version__, "cpu_threads": 1,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "ms_per_update": {}}
    for dev in devs:
        for kind in ("td3", "rtd3", "varibad"):
            fn = td3_update_fn(dev) if kind == "td3" else rec_update_fn(dev, kind)
            ms = 1e3 * timed(fn, dev, n_fast if kind == "td3" else n_rec)
            res["ms_per_update"][f"{kind}_{dev.type}"] = round(ms, 3)
            print(f"{kind:8s} {dev.type:5s} {ms:9.2f} ms per update", flush=True)
    if torch.cuda.is_available():
        for kind in ("td3", "rtd3", "varibad"):
            res[f"speedup_{kind}"] = round(res["ms_per_update"][f"{kind}_cpu"] / res["ms_per_update"][f"{kind}_cuda"], 2)
        res["shared_td3_updates_per_s"] = {}
        for k in (1, 2, 4, 8):
            r = shared_gpu(k, n_fast)
            res["shared_td3_updates_per_s"][k] = round(r, 1)
            print(f"td3 x{k} processes on one GPU: {r:8.1f} updates/s in total", flush=True)
    print(json.dumps(res, indent=1))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
