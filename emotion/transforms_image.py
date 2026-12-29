"""Grayscale preprocessing transform for the 112x112 Emotion EfficientNet-B0 model."""

from __future__ import annotations

from torchvision import transforms

EMOTION_IMAGE_SIZE = 112

transforms_image = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((EMOTION_IMAGE_SIZE, EMOTION_IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])
