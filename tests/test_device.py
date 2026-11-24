"""Device support (utils/device.py): the CPU default is unchanged and deterministic; a GPU, when present, trains and
hands back CPU modules.

Bit-identity with the code before device support was checked on 2026-11-23 on the laptop (Apple M1 Max, torch 2.10.0):
tiny trainings of td3_vec (network and projected cases with a refresh), rtd3 and varibad_td3 gave the same parameter
digests before and after the change. CPU numerics differ across platforms, so test_reference_digests runs only there.
"""
from __future__ import annotations

import hashlib
import platform

import numpy as np
import pytest
import torch

from protorl.actors import extract_medoids
from protorl.agents.rtd3 import RecTD3Config, train_rtd3
from protorl.agents.td3_vec import MLPPolicy, ProjectedCasePolicy, VecTD3Config, train_td3_vec
from protorl.agents.varibad_td3 import VariBADConfig, train_varibad_td3
from protorl.utils.device import train_device

D_OBS, A = 5, 2
WD = np.random.default_rng(123).normal(0, 0.3, (D_OBS + A, D_OBS))


def toy_env(n_extra: int):
    def reset(n, rng):
        return {"x": rng.normal(0, 1, (n, D_OBS)), "last": np.zeros((n, n_extra))}

    def observe(s):
        return np.c_[s["x"], s["last"]] if n_extra else s["x"].copy()

    def step(s, a, rng):
        x2 = np.tanh(np.c_[s["x"], a] @ WD) + 0.05 * rng.normal(0, 1, s["x"].shape)
        v = x2[:, :1]
        y = v + 0.5 * rng.normal(0, 1, v.shape)
        return {"x": x2, "last": np.c_[v, y][:, :n_extra]}, (x2 ** 2).sum(1) + 0.1 * (a ** 2).sum(1)
    return reset, observe, step


def digest(mod) -> str:
    h = hashlib.sha256()
    for k, v in sorted(mod.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def train_all(steps: int = 6000, rec_steps: int = 3000) -> dict:
    torch.set_num_threads(1)
    out = {}
    cfg = VecTD3Config(total_steps=steps, n_env=4, horizon=50, warmup=1000, batch=32, hidden=32, eval_every=2000)
    actor, info = train_td3_vec(*toy_env(0), lambda O: MLPPolicy(O.shape[1], A, 1.0, hidden=32, mean=O.mean(0),
                                                                    std=O.std(0) + 1e-6),
                                A, 1.0, cfg, seed=7, eval_fn=lambda act: float(act(torch.zeros(3, D_OBS)).sum().detach()))
    out["td3_mlp"] = actor
    cfg2 = VecTD3Config(total_steps=steps, n_env=4, horizon=50, warmup=1000, batch=32, hidden=32, eval_every=10**9,
                        refresh_steps=(steps // 2,), refresh_window=steps // 4)

    def mk_cases(O):
        m, s = O.mean(0), O.std(0) + 1e-6
        return ProjectedCasePolicy(O[extract_medoids((O - m) / s, 6, seed=7)], 1.0, tau=1.0, mean=m, std=s, A=A,
                                   latent=4, hidden=8)
    out["td3_cases_refresh"], _ = train_td3_vec(*toy_env(0), mk_cases, A, 1.0, cfg2, seed=7)
    rc = RecTD3Config(total_steps=rec_steps, n_env=4, horizon=50, warmup=600, hidden=32, rnn_hidden=16, batch_seqs=8,
                      seq_len=10, burn_in=5, eval_every=1000)
    out["rtd3"], _ = train_rtd3(*toy_env(2), A, 1.0, rc, seed=7, eval_fn=lambda act: 0.0)
    vc = VariBADConfig(total_steps=rec_steps, n_env=4, horizon=50, warmup=600, hidden=32, rnn_hidden=16, latent=3,
                       dec_hidden=16, batch_seqs=8, seq_len=10, burn_in=5, window=3, eval_every=1000)
    out["varibad"], _ = train_varibad_td3(*toy_env(2), A, 1.0, vc, seed=7, n_obs=D_OBS, eval_fn=lambda act: 0.0)
    return out


REFERENCE = {"td3_mlp": "de3f6eaec69c7824", "td3_cases_refresh": "27f2ae7a080f71dd", "rtd3": "4d464371670b55a8",
             "varibad": "3d279dd6f206757b"}


def test_default_is_cpu(monkeypatch):
    monkeypatch.delenv("PROTORL_DEVICE", raising=False)
    assert train_device().type == "cpu"


@pytest.mark.skipif(torch.cuda.is_available(), reason="CUDA present")
def test_cuda_request_fails_loudly(monkeypatch):
    monkeypatch.setenv("PROTORL_DEVICE", "cuda")
    with pytest.raises(RuntimeError):
        train_device()


def test_cpu_deterministic(monkeypatch):
    monkeypatch.delenv("PROTORL_DEVICE", raising=False)
    a = {k: digest(v) for k, v in train_all(steps=3000, rec_steps=1500).items()}
    b = {k: digest(v) for k, v in train_all(steps=3000, rec_steps=1500).items()}
    assert a == b


@pytest.mark.skipif(not (platform.system() == "Darwin" and platform.machine() == "arm64" and torch.__version__ == "2.10.0"),
                    reason="reference digests were recorded on the laptop (Apple M1, torch 2.10.0)")
def test_reference_digests(monkeypatch):
    monkeypatch.delenv("PROTORL_DEVICE", raising=False)
    assert {k: digest(v) for k, v in train_all().items()} == REFERENCE


ACCEL = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else None)


@pytest.mark.skipif(ACCEL is None, reason="no GPU")
def test_gpu_path_returns_cpu_modules(monkeypatch):
    monkeypatch.setenv("PROTORL_DEVICE", ACCEL)
    for name, mod in train_all(steps=3000, rec_steps=1500).items():
        params = list(mod.parameters()) + list(mod.buffers())
        assert all(p.device.type == "cpu" for p in params), name
        assert all(torch.isfinite(p).all() for p in params), name
