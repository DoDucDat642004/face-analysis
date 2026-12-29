"""Inference functions for single-image, URL, and batched Gender-Race-Age prediction."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import requests
import torch
from PIL import Image, UnidentifiedImageError

from face_analysis.core.device import get_device
from face_analysis.core.labels import IDX_TO_AGE, IDX_TO_GENDER, IDX_TO_RACE
from gender_race_age.transform_image import transforms_image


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


def decode_age_ordinal(logits: torch.Tensor) -> torch.Tensor:
    """Decode ordinal age logits by counting cumulative threshold probabilities > 0.5."""
    probs = torch.sigmoid(logits)
    return (probs > 0.5).sum(dim=1).long()


@torch.inference_mode()
def predict_from_image(model, image, image_tensor: bool = False, device=None) -> dict[str, str]:
    target_device = _infer_model_device(model, device)
    if image_tensor:
        img_tensor = image.to(target_device)
    elif isinstance(image, (str, Path)):
        img_tensor = load_image(image).to(target_device)
    else:
        img_tensor = transforms_image(image).unsqueeze(0).to(target_device)

    model.eval()
    outputs = model(img_tensor)

    pred_gender_idx = int(outputs["gender"].argmax(dim=1).item())
    pred_race_idx = int(outputs["race"].argmax(dim=1).item())
    pred_age_idx = int(decode_age_ordinal(outputs["age"]).item())

    return {
        "gender": IDX_TO_GENDER[pred_gender_idx],
        "race": IDX_TO_RACE[pred_race_idx],
        "age": IDX_TO_AGE[pred_age_idx],
    }


@torch.inference_mode()
def predict_batch_gra(model, batch_tensor: torch.Tensor) -> list[dict[str, str]]:
    """Run batched GRA inference using canonical label mappings."""
    model.eval()
    outputs = model(batch_tensor)

    gender_idxs = outputs["gender"].argmax(dim=1).cpu().numpy()
    race_idxs = outputs["race"].argmax(dim=1).cpu().numpy()
    age_idxs = decode_age_ordinal(outputs["age"]).cpu().numpy()

    batch_size = int(batch_tensor.size(0))
    return [
        {
            "gender": IDX_TO_GENDER[int(gender_idxs[i])],
            "race": IDX_TO_RACE[int(race_idxs[i])],
            "age": IDX_TO_AGE[int(age_idxs[i])],
        }
        for i in range(batch_size)
    ]


@torch.inference_mode()
def predict_from_url(model, url: str, show_image: bool = False, device=None):
    del show_image
    try:
        from face_analysis.core.safe_http import fetch_safe_image_bytes

        payload = fetch_safe_image_bytes(url, timeout=10)
        image = Image.open(BytesIO(payload)).convert("RGB")
    except (UnidentifiedImageError, ValueError, requests.RequestException):
        return None

    target_device = _infer_model_device(model, device)
    img_tensor = transforms_image(image).unsqueeze(0).to(target_device)
    return predict_from_image(model, img_tensor, image_tensor=True, device=target_device)
