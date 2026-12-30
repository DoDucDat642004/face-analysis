"""Behavioral tests for typed AnalysisReport separation, charts, and CSV/Excel exports."""

from __future__ import annotations

import csv
import importlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

# Pre-load matplotlib Agg canvas before any targeted sys.modules patches so submodules stay bound.
importlib.import_module("matplotlib.backends.backend_agg")
importlib.import_module("matplotlib.figure")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class AnalyticsAndExportsTests(unittest.TestCase):
    def test_empty_input_returns_none(self):
        stats = importlib.import_module("face_analysis.analysis.statistics")
        self.assertIsNone(stats.analyze_people({}))

    def test_sparse_emotion_conf_and_unconfirmed_track_filtering(self):
        stats = importlib.import_module("face_analysis.analysis.statistics")
        records = importlib.import_module("face_analysis.core.records")

        t1 = records.PersonTrackHistory(person_id=1)
        t1.record("happy", 0.95, "Male", "Latino_Hispanic", "20-29", frame=1, time_sec=0.04)
        t1.record("happy", 0.91, "Male", "Latino_Hispanic", "20-29", frame=2, time_sec=0.08)
        t1.record("happy", 0.87, "Male", "Latino_Hispanic", "20-29", frame=3, time_sec=0.12)

        t2 = records.PersonTrackHistory(person_id=2)
        t2.record("neutral", None, "Female", "Asian", "30-39", frame=2, time_sec=0.08)
        t2.record("neutral", None, "Female", "Asian", "30-39", frame=3, time_sec=0.12)
        t2.record("neutral", None, "Female", "Asian", "30-39", frame=4, time_sec=0.16)

        t3 = records.PersonTrackHistory(person_id=3)
        t3.record("sad", 0.88, "Male", "White", "40-59", frame=4, time_sec=0.16)
        t3.record("sad", 0.84, "Male", "White", "40-59", frame=5, time_sec=0.20)
        t3.record("sad", 0.86, "Male", "White", "40-59", frame=6, time_sec=0.24)

        ghost = records.PersonTrackHistory(person_id=99)
        ghost.record("angry", 0.51, "Male", "Black", "0-9", frame=1, time_sec=0.04)

        with tempfile.TemporaryDirectory() as tmp:
            report = stats.analyze_people({1: t1, 2: t2, 3: t3, 99: ghost}, output_dir=tmp, min_frames=3)
            self.assertIsNotNone(report)
            self.assertEqual([p.person_id for p in report.people], [1, 2, 3])
            self.assertEqual(len(report.emotion_confidences), 6)
            self.assertEqual(len(report.timeline), 9)

            people_csv = Path(tmp) / "people_summary.csv"
            timeline_csv = Path(tmp) / "emotion_timeline.csv"
            self.assertTrue(people_csv.is_file())
            self.assertTrue(timeline_csv.is_file())

            with people_csv.open(encoding="utf-8") as fh:
                p_rows = list(csv.DictReader(fh))
            self.assertEqual(len(p_rows), 3)
            self.assertEqual([int(r["person_id"]) for r in p_rows], [1, 2, 3])
            self.assertEqual(p_rows[0]["race"], "Latino_Hispanic")
            self.assertEqual(p_rows[1]["mean_emotion_conf"], "")

            with timeline_csv.open(encoding="utf-8") as fh:
                tl_rows = list(csv.DictReader(fh))
            self.assertEqual(len(tl_rows), 9)

            for expected_png in (
                "statistics_counts.png",
                "statistics_percent.png",
                "emotion_gender.png",
                "emotion_gender_heatmap.png",
                "emotion_age_heatmap.png",
                "emotion_race_heatmap.png",
                "emotion_confidence.png",
                "emotion_timeline.png",
            ):
                self.assertTrue((Path(tmp) / expected_png).is_file(), f"Missing {expected_png}")

    def test_race_heatmap_never_overwritten_by_gender_and_pure_matplotlib_works_without_seaborn(self):
        records = importlib.import_module("face_analysis.core.records")
        t1 = records.PersonTrackHistory(person_id=1)
        t1.record("happy", 0.93, "Male", "Latino", "20-29")
        t2 = records.PersonTrackHistory(person_id=2)
        t2.record("sad", 0.89, None, "Asian", "30-39")

        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(sys.modules, {"seaborn": None}):
            stats = importlib.import_module("face_analysis.analysis.statistics")

            rendered_crosstabs: list[tuple[str, list[str]]] = []
            orig_heatmap = stats._plot_heatmap

            def spy_plot_heatmap(df, row_col, col_col, title, save_path, **kwargs):
                rendered_crosstabs.append((col_col, sorted(df[col_col].unique().tolist()) if not df.empty else []))
                return orig_heatmap(df, row_col, col_col, title, save_path, **kwargs)

            with mock.patch.object(stats, "_plot_heatmap", side_effect=spy_plot_heatmap):
                report = stats.analyze_people({1: t1, 2: t2}, output_dir=tmp, min_frames=1)

            race_calls = [c for c in rendered_crosstabs if c[0] == "Race"]
            self.assertEqual(len(race_calls), 1)
            self.assertEqual(race_calls[0][1], ["Asian", "Latino_Hispanic"])

            excel_path = Path(tmp) / "people_summary.xlsx"
            self.assertTrue(excel_path.is_file())
            with pd.ExcelFile(excel_path) as xf:
                self.assertIn("People", xf.sheet_names)
                self.assertIn("Race", xf.sheet_names)
            race_df = pd.read_excel(excel_path, sheet_name="Race")
            self.assertIn("Latino_Hispanic", set(race_df["Race"].tolist()))
            self.assertEqual(len(report.people), 2)


if __name__ == "__main__":
    unittest.main()
