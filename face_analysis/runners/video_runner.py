"""Video file face analysis runner delegating to the unified capture stream pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from face_analysis.core.records import AnalysisReport
from face_analysis.runners.pipeline import run_capture_stream


def run_video(
    input_path: str,
    output_dir: str | Path,
    ctx: dict[str, Any],
    show: bool = True,
) -> AnalysisReport | None:
    """Analyze a video file with confirmed Re-ID face tracking and export analytics."""
    return run_capture_stream(
        source=input_path,
        output_dir=output_dir,
        output_video_name="result_video.mp4",
        window_title="Video Face Analysis",
        ctx=ctx,
        show=show,
        pace_to_fps=True,
    )
