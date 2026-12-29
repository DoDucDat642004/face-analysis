"""Standalone URL face-crop emotion demo entrypoint."""

from __future__ import annotations

from ultralytics import YOLO

from emotion.load_emotion_model import load_model
from emotion.predict import predict_from_image
from face_analysis.config import Config
from face_analysis.core.device import get_device
from face_analysis.core.url_demo import run_url_face_crop_demo

DEFAULT_DEMO_URL = "https://img.lovepik.com/photo/60177/2960.jpg_wh860.jpg"


def main(url: str = DEFAULT_DEMO_URL) -> None:
    cfg = Config()
    device = get_device()
    emo_model, idx_to_label = load_model(
        path_emotion_model=cfg.EMOTION_MODEL,
        jit_model_path=cfg.EMOTION_JIT_MODEL,
        device=device,
    )
    if emo_model is None:
        raise RuntimeError("Emotion model artifact could not be loaded.")

    yolo_model = YOLO(cfg.YOLO_MODEL)

    def _format_prediction(face_crop, idx: int) -> str:
        pred_label, pred_conf, _, _ = predict_from_image(
            emo_model,
            face_crop,
            idx_to_label,
            image_tensor=False,
            device=device,
        )
        return f"Face {idx}: {pred_label} ({pred_conf:.2f})"

    run_url_face_crop_demo(url, yolo_model, _format_prediction, conf=cfg.YOLO_CONF)


if __name__ == "__main__":
    main()
