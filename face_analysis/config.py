"""Repository-anchored runtime model configuration for DetectFace."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


class Config:
    YOLO_MODEL: str = str(REPO_ROOT / "yolo/model/yolo11n_openvino_model")
    EMOTION_JIT_MODEL: str = str(REPO_ROOT / "emotion/model/model_emotion.pt")
    EMOTION_MODEL: str = str(REPO_ROOT / "emotion/model/best_emotion.pth")
    GRA_JIT_MODEL: str = str(REPO_ROOT / "gender_race_age/model/model_gra.pt")
    GRA_MODEL: str = str(REPO_ROOT / "gender_race_age/model/best_model.pt")
    YOLO_CONF: float = 0.5
    MIN_TRACK_FRAMES: int = 3
