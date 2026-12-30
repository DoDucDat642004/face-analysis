"""Regression tests for DetectFace SSRF protection, weights_only=True, bounded Re-ID gallery, and CI pip install."""

import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]


class DetectFacePhase23RegressionTests(unittest.TestCase):
    def test_ci_workflow_installs_python_dependencies(self):
        ci = (REPO_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        self.assertIn("pip install", ci)

    def test_checkpoint_loaders_enforce_weights_only_true(self):
        for rel in ("emotion/load_emotion_model.py", "gender_race_age/load_gra_model.py"):
            src = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertIn("weights_only=True", src, f"Missing weights_only=True in {rel}")

    def test_safe_http_rejects_private_loopback_and_non_http_urls(self):
        from face_analysis.core.safe_http import validate_public_http_url

        for bad in (
            "file:///etc/passwd",
            "http://127.0.0.1:8080/img.jpg",
            "http://localhost/img.jpg",
            "http://169.254.169.254/latest/meta-data/",
            "http://192.168.1.10/cam.jpg",
        ):
            with self.subTest(url=bad), self.assertRaises(ValueError):
                validate_public_http_url(bad)

    def test_face_tracker_bounds_reid_gallery_growth(self):
        from face_analysis.core.tracker import FaceTracker

        tracker = FaceTracker(max_age=1, min_hits=1, reid_max_age=5, max_gallery_size=8)
        frame = np.full((120, 120, 3), 128, dtype=np.uint8)
        for i in range(25):
            tracker.update([[10, 10, 50, 50, 0.95]], frame_shape=(120, 120), frame=frame)
            for _ in range(3):
                tracker.update([], frame_shape=(120, 120), frame=frame)
            frame = np.roll(frame, shift=i + 1, axis=0)
        self.assertLessEqual(len(tracker._gallery), 8)
