"""OpenCV BGR crop to PyTorch tensor preprocessing bridge."""

from __future__ import annotations

import cv2
from PIL import Image


def image_to_tensor(face_crop, transform):
    """Convert an OpenCV BGR NumPy array crop to RGB PIL format and apply ``transform``."""
    rgb_image = Image.fromarray(cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB))
    return transform(rgb_image)
