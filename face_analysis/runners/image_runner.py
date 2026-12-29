"""Static image face analysis runner built on the unified frame pipeline."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import cv2

from face_analysis.analysis.statistics import analyze_people
from face_analysis.core.records import AnalysisReport, PersonTrackHistory
from face_analysis.runners.pipeline import process_frame


def run_image(img_path: str, output_dir: str | Path, ctx: dict[str, Any]) -> AnalysisReport | None:
    """Detect, classify, annotate, and export face analytics for a single image."""
    frame = cv2.imread(str(img_path))
    if frame is None:
        raise RuntimeError(f"Cannot read image from path: {img_path}")

    os.makedirs(output_dir, exist_ok=True)
    tracks_store: dict[int, PersonTrackHistory] = {}

    process_frame(frame, ctx, tracks_store, tracker=None, frame_idx=None, fps=None)

    save_path = os.path.join(str(output_dir), "result_image.jpg")
    cv2.imwrite(save_path, frame)
    return analyze_people(tracks_store, output_dir=output_dir, min_frames=1)
