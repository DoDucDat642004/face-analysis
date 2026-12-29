from __future__ import annotations

import warnings
from pathlib import Path

import torch


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_torchscript(path: str | Path, map_location=None):
    """Load a serialized TorchScript archive across PyTorch <2.16 and PyTorch >=2.16."""
    jit_ns = getattr(torch, "jit", None)
    loader = getattr(jit_ns, "load", None)
    if loader is None:
        loader = getattr(getattr(jit_ns, "_serialization", None), "load", None)
    if loader is None:
        raise RuntimeError("PyTorch runtime does not provide TorchScript deserialization support.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        return loader(str(path), map_location=map_location)
