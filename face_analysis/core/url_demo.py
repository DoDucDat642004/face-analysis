"""Shared URL face-crop demo helper eliminating duplicate standalone script logic."""

from __future__ import annotations

from collections.abc import Callable
from io import BytesIO

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError


def run_url_face_crop_demo(
    url: str,
    yolo_model,
    crop_predictor: Callable[[Image.Image, int], str],
    *,
    conf: float = 0.5,
    timeout: int = 10,
) -> list[str]:
    """Download an image URL, detect faces with YOLO, and invoke ``crop_predictor`` per face."""
    from face_analysis.core.safe_http import fetch_safe_image_bytes

    payload = fetch_safe_image_bytes(url, timeout=timeout)
    try:
        img_pil = Image.open(BytesIO(payload)).convert("RGB")
    except UnidentifiedImageError as exc:
        raise ValueError(f"Cannot decode image from URL {url}") from exc

    img_bgr = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    results = yolo_model.predict(img_bgr, conf=conf, verbose=False)
    boxes = results[0].boxes.xyxy.cpu().numpy() if results else []

    if len(boxes) == 0:
        print("Không tìm thấy khuôn mặt nào trong ảnh.")
        return []

    h, w = img_bgr.shape[:2]
    summaries: list[str] = []
    for idx, box in enumerate(boxes, start=1):
        x1, y1, x2, y2 = map(int, box[:4])
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        face_crop = img_pil.crop((x1, y1, x2, y2))
        line = crop_predictor(face_crop, idx)
        print(line)
        summaries.append(line)
    return summaries
