"""Standalone URL face-crop Gender-Race-Age demo entrypoint."""

from __future__ import annotations

from ultralytics import YOLO

from face_analysis.config import Config
from face_analysis.core.device import get_device
from face_analysis.core.url_demo import run_url_face_crop_demo
from gender_race_age.load_gra_model import load_model
from gender_race_age.predict import predict_from_image

DEFAULT_DEMO_URL = "https://img.lovepik.com/photo/60177/2960.jpg_wh860.jpg"


def main(url: str = DEFAULT_DEMO_URL) -> None:
    cfg = Config()
    device = get_device()
    gra_model = load_model(
        path_gra_model=cfg.GRA_MODEL,
        script_path=cfg.GRA_JIT_MODEL,
        device=device,
    )
    if gra_model is None:
        raise RuntimeError("Gender-Race-Age model artifact could not be loaded.")

    yolo_model = YOLO(cfg.YOLO_MODEL)

    def _format_prediction(face_crop, idx: int) -> str:
        res = predict_from_image(gra_model, face_crop, image_tensor=False, device=device)
        return f"Face {idx}: {res['gender']} | {res['race']} | {res['age']}"

    run_url_face_crop_demo(url, yolo_model, _format_prediction, conf=cfg.YOLO_CONF)


if __name__ == "__main__":
    main()
