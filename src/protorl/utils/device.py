"""Where networks train: PROTORL_DEVICE (default 'cpu', the setting of every run before the S experiments).

On the cluster a job is given one GPU through CUDA_VISIBLE_DEVICES (by UUID) and PROTORL_DEVICE=cuda. Environments,
filters, replay buffers and the rules stay on the CPU; only the networks and their minibatches move to the GPU, and
the trainers return their modules on the CPU, so saving, loading and every rollout are unchanged. With the default,
the CPU code path is bit-identical to the code before device support (tests/test_device.py). Runs on a GPU are not
bit-reproducible (CUDA's random streams and reduction order differ), so a comparison never mixes devices within one
experiment; the device is recorded in every manifest.
"""
from __future__ import annotations

import copy
import os

import torch


def train_device() -> torch.device:
    """The device named by PROTORL_DEVICE. A GPU job fails loudly rather than run slowly on the CPU."""
    dev = torch.device(os.environ.get("PROTORL_DEVICE", "cpu").strip() or "cpu")
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("PROTORL_DEVICE=cuda but no CUDA device is visible (check CUDA_VISIBLE_DEVICES)")
    if dev.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("PROTORL_DEVICE=mps but MPS is not available")
    return dev


def cpu_copy(module, dev: torch.device):
    """The module itself when training on the CPU; otherwise a CPU copy, for evaluation callbacks."""
    return module if dev.type == "cpu" else copy.deepcopy(module).cpu()


def soft_update(net, tgt, polyak: float, dev: torch.device) -> None:
    """Polyak averaging of the target's parameters (call under torch.no_grad()). On the CPU this is the original
    per-parameter loop, so earlier runs are reproduced exactly; on a GPU two fused foreach ops save kernel launches."""
    if dev.type == "cpu":
        for p, pt in zip(net.parameters(), tgt.parameters()):
            pt.mul_(1 - polyak).add_(polyak * p)
    else:
        tp, sp = list(tgt.parameters()), list(net.parameters())
        torch._foreach_mul_(tp, 1 - polyak)
        torch._foreach_add_(tp, sp, alpha=polyak)


def describe() -> dict:
    """What a manifest records about the training device."""
    name = os.environ.get("PROTORL_DEVICE", "cpu").strip() or "cpu"
    out = {"device": name, "torch": torch.__version__}
    if name.startswith("cuda") and torch.cuda.is_available():
        out.update(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda,
                   cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    return out
