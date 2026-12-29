"""Excel export utilities writing normalized People, distribution, confidence, and Timeline sheets."""

from __future__ import annotations

import importlib.util
from collections import Counter
from pathlib import Path

import pandas as pd

from face_analysis.core.records import AnalysisReport


def _select_excel_engine() -> str:
    if importlib.util.find_spec("xlsxwriter") is not None:
        return "xlsxwriter"
    if importlib.util.find_spec("openpyxl") is not None:
        return "openpyxl"
    raise RuntimeError("Neither 'xlsxwriter' nor 'openpyxl' is installed for Excel export.")


def export_people_excel(report: AnalysisReport, output_dir: str | Path = "output") -> Path:
    """Export normalized multi-sheet ``people_summary.xlsx`` from ``AnalysisReport``."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    excel_path = out_dir / "people_summary.xlsx"

    engine = _select_excel_engine()
    with pd.ExcelWriter(excel_path, engine=engine) as writer:
        people_df = pd.DataFrame([p.to_dict() for p in report.people])
        people_df.to_excel(writer, sheet_name="People", index=False)

        category_attrs = {
            "Emotion": [p.emotion for p in report.people if p.emotion is not None],
            "Gender": [p.gender for p in report.people if p.gender is not None],
            "Race": [p.race for p in report.people if p.race is not None],
            "Age": [p.age for p in report.people if p.age is not None],
        }
        for sheet_name, values in category_attrs.items():
            if not values:
                continue
            counter = Counter(values)
            df = pd.DataFrame(counter.items(), columns=[sheet_name, "Count"]).sort_values(
                "Count", ascending=False
            )
            df["Percent (%)"] = ((df["Count"] / df["Count"].sum()) * 100.0).round(2)
            df.to_excel(writer, sheet_name=sheet_name, index=False)

        if report.emotion_confidences:
            df_conf = pd.DataFrame({"Emotion_confidence": report.emotion_confidences})
            df_conf.to_excel(writer, sheet_name="Emotion_confidence", index=False)

        if report.timeline:
            df_timeline = pd.DataFrame([obs.to_dict() for obs in report.timeline])
            df_timeline.to_excel(writer, sheet_name="Timeline", index=False)

    return excel_path
