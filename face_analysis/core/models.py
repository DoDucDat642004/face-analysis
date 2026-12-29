"""Unified model initialization for YOLOv11n, Emotion, and Gender-Race-Age models."""

from __future__ import annotations

from ultralytics import YOLO

from emotion.load_emotion_model import load_model as load_emotion_model
from gender_race_age.load_gra_model import load_model as load_gra_model


def load_models(cfg, device):
    yolo = YOLO(cfg.YOLO_MODEL)

    emo_model, idx_to_label = load_emotion_model(
        path_emotion_model=cfg.EMOTION_MODEL,
        jit_model_path=getattr(cfg, "EMOTION_JIT_MODEL", None),
        device=device,
    )
    if emo_model is None:
        raise RuntimeError("Unable to load Emotion model artifact.")

    gra_model = load_gra_model(
        path_gra_model=cfg.GRA_MODEL,
        script_path=getattr(cfg, "GRA_JIT_MODEL", None),
        device=device,
    )
    if gra_model is None:
        raise RuntimeError("Unable to load Gender-Race-Age model artifact.")

    return yolo, emo_model, gra_model, idx_to_label
