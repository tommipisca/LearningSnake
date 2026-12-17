"""Where the networks compute: the processor (CPU) or a graphics card (GPU).

PyTorch names each place a device:
- "cpu": the processor. Always there, and the fastest for our small networks.
- "cuda": an NVIDIA graphics card. Needs the CUDA build of PyTorch.
- "xpu": an Intel graphics card, such as Arc. Needs the XPU build of PyTorch.

The game, and the states it produces, always live on the CPU. Only the
network and the batches it learns from move to the graphics card.
"""

import torch
from torch import nn

DEVICES = ("cpu", "cuda", "xpu", "auto")

# What to do when a graphics card is asked for but PyTorch cannot see it.
INSTALL_HINTS = {
    "cuda": (
        "PyTorch cannot see an NVIDIA graphics card. Install the CUDA build of PyTorch "
        "(see the README) and an up-to-date NVIDIA driver."
    ),
    "xpu": (
        "PyTorch cannot see an Intel graphics card. Install the XPU build of PyTorch "
        "(see the README) and an up-to-date Intel graphics driver."
    ),
}


def gpu_available(name: str) -> bool:
    """Whether PyTorch can compute on this kind of graphics card."""
    if name == "cuda":
        return torch.cuda.is_available()
    if name == "xpu":
        # Builds without Intel support have no torch.xpu at all.
        return hasattr(torch, "xpu") and torch.xpu.is_available()
    return False


def accelerators() -> list[str]:
    """The kinds of graphics card PyTorch can use here, best first."""
    return [name for name in ("cuda", "xpu") if gpu_available(name)]


def pick_device(name: str) -> torch.device:
    """The device for a --device choice: cpu, cuda, xpu, or auto (a GPU if there is one)."""
    if name not in DEVICES:
        raise ValueError(f"unknown device {name!r}: choose one of {DEVICES}")
    if name == "auto":
        found = accelerators()
        return torch.device(found[0] if found else "cpu")
    if name != "cpu" and not gpu_available(name):
        # SystemExit: the scripts stop with this message instead of a traceback.
        raise SystemExit(INSTALL_HINTS[name])
    return torch.device(name)


def device_name(device: torch.device) -> str:
    """A readable name, such as "cuda (NVIDIA GeForce RTX 4060)"."""
    if device.type == "cuda":
        return f"cuda ({torch.cuda.get_device_name(device)})"
    if device.type == "xpu":
        return f"xpu ({torch.xpu.get_device_name(device)})"
    return device.type


def model_device(model: nn.Module) -> torch.device:
    """The device a network's weights are on: its inputs must go there too.

    A module without weights (a fixed rule, in the tests) works on the CPU.
    """
    weight = next(model.parameters(), None)
    return weight.device if weight is not None else torch.device("cpu")
