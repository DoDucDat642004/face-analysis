"""CLI entrypoint for static image, video file, and live camera face analysis."""

from __future__ import annotations

import argparse

from emotion.transforms_image import transforms_image as emo_tf
from face_analysis.config import Config
from face_analysis.core.device import get_device
from face_analysis.core.models import load_models
from face_analysis.runners.camera_runner import run_camera
from face_analysis.runners.image_runner import run_image
from face_analysis.runners.video_runner import run_video
from gender_race_age.transform_image import transforms_image as gra_tf


def _resolve_camera_source(raw_input: str | None) -> int | str:
    if raw_input is None:
        return 0
    if raw_input.isdigit():
        return int(raw_input)
    return raw_input


def main() -> None:
    parser = argparse.ArgumentParser(description="Face Analysis System CLI")
    parser.add_argument(
        "--mode",
        choices=["image", "video", "camera"],
        required=True,
        help="Execution mode: static image, video file, or live camera/RTSP stream.",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Input image/video file path, camera index (default: 0), or RTSP URL.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="output",
        help="Output directory for annotated media, charts, and tabular reports.",
    )
    args = parser.parse_args()

    if args.mode in {"image", "video"} and not args.input:
        parser.error(f"--mode {args.mode} requires --input.")

    device = get_device()
    cfg = Config()
    models = load_models(cfg, device)
    ctx = {
        "device": device,
        "cfg": cfg,
        "models": models,
        "emo_tf": emo_tf,
        "gra_tf": gra_tf,
    }

    if args.mode == "image":
        run_image(args.input, args.output, ctx)
        return
    if args.mode == "video":
        run_video(args.input, args.output, ctx)
        return

    cam_source = _resolve_camera_source(args.input)
    run_camera(cam_source, args.output, ctx)


if __name__ == "__main__":
    main()
