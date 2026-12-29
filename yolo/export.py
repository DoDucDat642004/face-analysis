"""Export fine-tuned YOLOv11n PyTorch weights to OpenVINO IR format."""

from __future__ import annotations

from pathlib import Path

from ultralytics import YOLO

MODULE_DIR = Path(__file__).resolve().parent


def export_openvino(weights_path: str | Path | None = None) -> str:
    resolved = Path(weights_path) if weights_path is not None else MODULE_DIR / "model/yolo11n.pt"
    model = YOLO(str(resolved))
    return str(model.export(format="openvino"))


if __name__ == "__main__":
    export_openvino()
