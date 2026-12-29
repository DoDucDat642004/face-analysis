"""CSV export utilities keeping per-person entities and per-frame timeline events separate."""

from __future__ import annotations

import csv
from pathlib import Path

from face_analysis.core.records import AnalysisReport

PEOPLE_CSV_COLUMNS = [
    "person_id",
    "emotion",
    "gender",
    "race",
    "age",
    "mean_emotion_conf",
    "frames_seen",
]

TIMELINE_CSV_COLUMNS = [
    "person_id",
    "frame",
    "time",
    "emotion",
    "confidence",
]


def export_people_csv(report: AnalysisReport, output_dir: str | Path = "output") -> Path:
    """Write ``people_summary.csv`` (1 row/person) and ``emotion_timeline.csv`` (1 row/frame event)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    people_csv_path = out_dir / "people_summary.csv"
    with people_csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=PEOPLE_CSV_COLUMNS)
        writer.writeheader()
        for person in report.people:
            writer.writerow(person.to_dict())

    if report.timeline:
        timeline_csv_path = out_dir / "emotion_timeline.csv"
        with timeline_csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=TIMELINE_CSV_COLUMNS)
            writer.writeheader()
            for obs in report.timeline:
                writer.writerow(obs.to_dict())

    return people_csv_path
