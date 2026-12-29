"""Inference functions for single-image, URL, and batched emotion classification."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import requests
import torch
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError

from emotion.transforms_image import transforms_image
from face_analysis.core.device import get_device


def _infer_model_device(model, fallback_device=None):
    if fallback_device is not None:
        return fallback_device
    if hasattr(model, "parameters"):
        try:
            first_param = next(model.parameters(), None)
        except (TypeError, RuntimeError):
            first_param = None
        if first_param is not None and hasattr(first_param, "device"):
            return first_param.device
    return get_device()


def load_image(path: str | Path) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    return transforms_image(img).unsqueeze(0)


@torch.inference_mode()
def predict_from_image(
    model,
    image,
    idx_to_label: dict[int, str],
    top_k: int = 3,
    image_tensor: bool = False,
    show_plot: bool = False,
    device=None,
):
    del top_k, show_plot  # Preserved in signature for caller compatibility without UI side effects
    target_device = _infer_model_device(model, device)
    ordered_labels = [idx_to_label[i] for i in range(len(idx_to_label))]

    if image_tensor:
        img_tensor = image.to(target_device)
    elif isinstance(image, (str, Path)):
        img_tensor = load_image(image).to(target_device)
    else:
        img_tensor = transforms_image(image).unsqueeze(0).to(target_device)

    model.eval()
    outputs = model(img_tensor)
    probs = F.softmax(outputs, dim=1)
    max_conf, max_idx = torch.max(probs, dim=1)

    pred_label = ordered_labels[int(max_idx.item())]
    pred_conf = float(max_conf.item())
    probs_np = probs.cpu().numpy()[0]
    return pred_label, pred_conf, ordered_labels, probs_np


@torch.inference_mode()
def predict_from_url(
    model,
    url: str,
    idx_to_label: dict[int, str],
    top_k: int = 3,
    show_image: bool = False,
    device=None,
):
    del show_image
    try:
        from face_analysis.core.safe_http import fetch_safe_image_bytes

        payload = fetch_safe_image_bytes(url, timeout=10)
        image = Image.open(BytesIO(payload)).convert("RGB")
    except (UnidentifiedImageError, ValueError, requests.RequestException):
        return None, None

    target_device = _infer_model_device(model, device)
    img_tensor = transforms_image(image).unsqueeze(0).to(target_device)
    return predict_from_image(
        model,
        img_tensor,
        idx_to_label,
        top_k=top_k,
        image_tensor=True,
        device=target_device,
    )


@torch.inference_mode()
def predict_batch_emotion(model, batch_tensor: torch.Tensor, idx_to_label: dict[int, str]):
    """Run batched emotion inference and return ``(labels, confidences, prob_matrix)``."""
    model.eval()
    outputs = model(batch_tensor)
    probs = F.softmax(outputs, dim=1)
    max_confs, max_idxs = torch.max(probs, dim=1)

    idxs_np = max_idxs.cpu().numpy()
    confs_np = max_confs.cpu().numpy()
    probs_np = probs.cpu().numpy()

    batch_labels = [idx_to_label[int(i)] for i in idxs_np]
    batch_confs = [float(c) for c in confs_np]
    return batch_labels, batch_confs, probs_np
