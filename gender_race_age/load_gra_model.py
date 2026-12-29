"""Offline-safe TorchScript-first Gender-Race-Age model loader."""

from __future__ import annotations

from pathlib import Path

import torch

from face_analysis.core.device import get_device, load_torchscript
from gender_race_age.gra_model import MultiTaskEfficientNetB0

MODULE_DIR = Path(__file__).resolve().parent
DEFAULT_CKPT_PATH = MODULE_DIR / "model/best_model.pt"
DEFAULT_SCRIPT_PATH = MODULE_DIR / "model/model_gra.pt"


def load_model(
    path_gra_model: str | Path | None = None,
    script_path: str | Path | None = None,
    device=None,
):
    """Load the TorchScript GRA model directly when present; convert checkpoint offline if needed."""
    target_device = device if device is not None else get_device()
    ckpt_path = Path(path_gra_model) if path_gra_model is not None else DEFAULT_CKPT_PATH

    if script_path is not None:
        resolved_script = Path(script_path)
    elif ckpt_path.name == "model_gra.pt":
        resolved_script = ckpt_path
    else:
        resolved_script = DEFAULT_SCRIPT_PATH

    if not resolved_script.is_file():
        if not ckpt_path.is_file():
            return None

        gra_model = MultiTaskEfficientNetB0(pretrained_backbone=False)
        checkpoint = torch.load(str(ckpt_path), map_location=target_device, weights_only=True)
        state_dict = checkpoint["model_state_dict"]

        ignore_prefixes = ("criterion_", "log_var_")
        filtered_state = {}
        for key, value in state_dict.items():
            clean_key = key[len("module."):] if key.startswith("module.") else key
            if any(clean_key.startswith(prefix) for prefix in ignore_prefixes):
                continue
            filtered_state[clean_key] = value

        gra_model.load_state_dict(filtered_state, strict=False)
        gra_model.float().eval().to(target_device)

        script_fn = getattr(getattr(torch, "jit", None), "script", None)
        if not callable(script_fn):
            return gra_model

        try:
            resolved_script.parent.mkdir(parents=True, exist_ok=True)
            scripted_model = script_fn(gra_model)
            scripted_model.save(str(resolved_script))
        except (RuntimeError, TypeError, OSError):
            return gra_model

    gra_model = load_torchscript(resolved_script, map_location=target_device)
    gra_model.to(target_device)
    gra_model.eval()
    return gra_model
