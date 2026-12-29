"""Live camera/RTSP face analysis runner delegating to the unified capture stream pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from face_analysis.core.records import AnalysisReport
from face_analysis.runners.pipeline import run_capture_stream


def run_camera(
    cam_id: int | str,
    output_dir: str | Path,
    ctx: dict[str, Any],
    show: bool = True,
) -> AnalysisReport | None:
    """Analyze a live camera or RTSP stream with confirmed Re-ID face tracking."""
    return run_capture_stream(
        source=cam_id,
        output_dir=output_dir,
        output_video_name="camera_output.mp4",
        window_title="Camera Face Analysis",
        ctx=ctx,
        show=show,
        pace_to_fps=False,
    )
