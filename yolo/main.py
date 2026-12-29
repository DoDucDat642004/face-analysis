"""Standalone webcam YOLOv11n face detection demo without import-time side effects."""

from __future__ import annotations

import time

import cv2
from ultralytics import YOLO

from face_analysis.config import Config


def main(cam_id: int = 0) -> None:
    cfg = Config()
    model = YOLO(cfg.YOLO_MODEL, task="detect")
    cap = cv2.VideoCapture(cam_id)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera source: {cam_id}")

    try:
        while True:
            start_time = time.time()
            ret, frame = cap.read()
            if not ret:
                break

            results = model.predict(source=frame, conf=cfg.YOLO_CONF, save=False, verbose=False)
            for box in results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            fps = 1.0 / max(time.time() - start_time, 1e-6)
            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                2,
            )
            cv2.imshow("YOLO Face Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
