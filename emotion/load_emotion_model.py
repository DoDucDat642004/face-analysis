"""Offline-safe TorchScript-first Emotion model loader decoupled from training checkpoints."""

from __future__ import annotations

from pathlib import Path

import torch

from emotion.emotion_model import EmotionEfficientNet
from face_analysis.core.device import get_device, load_torchscript
from face_analysis.core.labels import EMOTION_TO_IDX, IDX_TO_EMOTION

MODULE_DIR = Path(__file__).resolve().parent
DEFAULT_CKPT_PATH = MODULE_DIR / "model/best_emotion.pth"
DEFAULT_JIT_PATH = MODULE_DIR / "model/model_emotion.pt"


def load_model(
    path_emotion_model: str | Path | None = None,
    jit_model_path: str | Path | None = None,
    device=None,
):
    """Load the TorchScript Emotion model directly when present; convert checkpoint only if needed."""
    target_device = device if device is not None else get_device()
    ckpt_path = Path(path_emotion_model) if path_emotion_model is not None else DEFAULT_CKPT_PATH

    if jit_model_path is not None:
        resolved_jit = Path(jit_model_path)
    elif ckpt_path.name == "model_emotion.pt":
        resolved_jit = ckpt_path
    else:
        resolved_jit = DEFAULT_JIT_PATH

    if resolved_jit.is_file():
        emotion_model = load_torchscript(resolved_jit, map_location=target_device)
        emotion_model.to(target_device)
        emotion_model.eval()
        return emotion_model, dict(IDX_TO_EMOTION)

    if not ckpt_path.is_file():
        return None, None

    checkpoint = torch.load(str(ckpt_path), map_location=target_device, weights_only=True)
    label_to_idx = checkpoint.get("label_to_idx", EMOTION_TO_IDX)
    idx_to_label = {int(idx): str(label) for label, idx in label_to_idx.items()}

    emotion_model = EmotionEfficientNet(num_classes=len(idx_to_label))
    state_dict = checkpoint["model_state"]
    cleaned_state = {
        (k[len("module."):] if k.startswith("module.") else k): v
        for k, v in state_dict.items()
    }
    emotion_model.load_state_dict(cleaned_state, strict=True)
    emotion_model.to(target_device).float().eval()

    trace_fn = getattr(getattr(torch, "jit", None), "trace", None)
    if not callable(trace_fn):
        return emotion_model, idx_to_label

    try:
        dummy_input = torch.randn(1, 1, 112, 112).to(target_device)
        scripted_model = trace_fn(emotion_model, dummy_input)
        resolved_jit.parent.mkdir(parents=True, exist_ok=True)
        scripted_model.save(str(resolved_jit))
        return scripted_model, idx_to_label
    except (RuntimeError, TypeError, OSError):
        return emotion_model, idx_to_label
