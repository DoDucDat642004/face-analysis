"""RGB preprocessing transform for the 112x112 Gender-Race-Age EfficientNet-B0 model."""

from __future__ import annotations

from torchvision import transforms

GRA_IMAGE_SIZE = 112
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

transforms_image = transforms.Compose([
    transforms.Resize((GRA_IMAGE_SIZE, GRA_IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])
