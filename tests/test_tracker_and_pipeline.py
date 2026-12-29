"""Behavioral tests for purified SORT, Re-ID FaceTracker, and unified frame pipeline."""

from __future__ import annotations

import importlib
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import matplotlib
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class TrackerAndPipelineTests(unittest.TestCase):
    def test_sort_imports_without_skimage_or_backend_hijack_or_rng_seed(self):
        backend_before = matplotlib.get_backend()
        np.random.seed(12345)
        expected_next = np.random.rand()
        np.random.seed(12345)

        with mock.patch.dict(sys.modules, {"skimage": None, "skimage.io": None}):
            sys.modules.pop("face_analysis.core.sort", None)
            sort_mod = importlib.import_module("face_analysis.core.sort")

        self.assertEqual(matplotlib.get_backend(), backend_before)
        self.assertAlmostEqual(np.random.rand(), expected_next)
        self.assertTrue(hasattr(sort_mod, "Sort"))

    def test_degenerate_boxes_never_divide_by_zero_or_emit_nan(self):
        sort_mod = importlib.import_module("face_analysis.core.sort")
        z = sort_mod.convert_bbox_to_z([10.0, 50.0, 40.0, 50.0])
        self.assertTrue(np.all(np.isfinite(z)))
        bbox = sort_mod.convert_x_to_bbox(np.array([25.0, 50.0, -5.0, -1.0]))
        self.assertTrue(np.all(np.isfinite(bbox)))

    def test_startup_frames_do_not_bypass_min_hits_confirmation(self):
        tracker_mod = importlib.import_module("face_analysis.core.tracker")
        tracker = tracker_mod.FaceTracker(max_age=15, min_hits=3, iou_threshold=0.3)

        # Single-frame ghost detection on frame 1 must NOT be emitted when min_hits=3
        tracks_f1 = tracker.update([[20, 20, 80, 80, 0.9]], frame_shape=(240, 320))
        self.assertEqual(tracks_f1, [], "1-frame detection on frame 1 must not bypass min_hits=3")
        tracks_f2 = tracker.update([[21, 20, 81, 80, 0.9]], frame_shape=(240, 320))
        self.assertEqual(tracks_f2, [], "2-frame detection must still await 3rd hit")
        tracks_f3 = tracker.update([[22, 20, 82, 80, 0.9]], frame_shape=(240, 320))
        self.assertEqual(len(tracks_f3), 1)
        self.assertEqual(tracks_f3[0][4], 1)

    def test_independent_tracker_instances_have_isolated_person_ids(self):
        tracker_mod = importlib.import_module("face_analysis.core.tracker")
        t1 = tracker_mod.FaceTracker(max_age=10, min_hits=1)
        t2 = tracker_mod.FaceTracker(max_age=10, min_hits=1)

        r1 = t1.update([[10, 10, 60, 60, 0.95]], frame_shape=(200, 200))
        r2 = t2.update([[30, 30, 90, 90, 0.95]], frame_shape=(200, 200))
        self.assertEqual(r1[0][4], 1)
        self.assertEqual(r2[0][4], 1)

    def test_post_kalman_negative_coordinates_are_clamped_inside_frame(self):
        tracker_mod = importlib.import_module("face_analysis.core.tracker")
        tracker = tracker_mod.FaceTracker(max_age=10, min_hits=1, iou_threshold=0.1)
        frame = np.full((240, 320, 3), 120, dtype=np.uint8)

        tracker.update([[30, 20, 90, 90, 0.95]], frame_shape=(240, 320), frame=frame)
        tracks = tracker.update([[-18, -10, 42, 60, 0.95]], frame_shape=(240, 320), frame=frame)
        self.assertEqual(len(tracks), 1)
        x1, y1, x2, y2, pid = tracks[0]
        self.assertGreaterEqual(x1, 0)
        self.assertGreaterEqual(y1, 0)
        self.assertLessEqual(x2, 320)
        self.assertLessEqual(y2, 240)
        self.assertGreater(frame[y1:y2, x1:x2].size, 0)
        self.assertEqual(pid, 1)

    def test_appearance_reid_preserves_person_id_across_occlusion_and_large_shift(self):
        tracker_mod = importlib.import_module("face_analysis.core.tracker")
        tracker = tracker_mod.FaceTracker(
            max_age=5,
            min_hits=2,
            iou_threshold=0.3,
            reid_max_age=120,
            reid_similarity_threshold=0.80,
        )
        rng = np.random.default_rng(7)
        face_a = rng.integers(35, 220, size=(60, 50, 3), dtype=np.uint8)
        face_b = np.zeros((60, 50, 3), dtype=np.uint8)
        face_b[:, :, 0] = 240
        face_b[:30, :, 2] = 210

        # Person A appears on left for 3 frames -> confirmed as ID 1
        for _ in range(3):
            canvas = np.zeros((240, 320, 3), dtype=np.uint8)
            canvas[40:100, 20:70] = face_a
            tracks = tracker.update([[20, 40, 70, 100, 0.95]], frame_shape=(240, 320), frame=canvas)
        self.assertEqual(tracks[0][4], 1)

        # Person A leaves frame for 20 frames (> max_age=5 so Kalman track expires)
        empty_canvas = np.zeros((240, 320, 3), dtype=np.uint8)
        for _ in range(20):
            tracker.update([], frame_shape=(240, 320), frame=empty_canvas)

        # Person A re-enters on far right (IoU=0 with old box, +mild lighting shift) -> must recover ID 1
        shifted_face_a = np.clip(face_a.astype(np.int32) + 12, 0, 255).astype(np.uint8)
        for _ in range(2):
            canvas = np.zeros((240, 320, 3), dtype=np.uint8)
            canvas[120:180, 230:280] = shifted_face_a
            tracks_reentry = tracker.update([[230, 120, 280, 180, 0.94]], frame_shape=(240, 320), frame=canvas)
        self.assertEqual(len(tracks_reentry), 1)
        self.assertEqual(tracks_reentry[0][4], 1, "Same face re-entering after occlusion/jump must recover ID 1")

        # Visually distinct Person B enters alongside Person A -> must receive ID 2
        for _ in range(2):
            canvas = np.zeros((240, 320, 3), dtype=np.uint8)
            canvas[120:180, 230:280] = shifted_face_a
            canvas[30:90, 30:80] = face_b
            both = tracker.update(
                [[230, 120, 280, 180, 0.94], [30, 30, 80, 90, 0.93]],
                frame_shape=(240, 320),
                frame=canvas,
            )
        ids_by_x = {b[0]: b[4] for b in both}
        self.assertEqual(ids_by_x[230], 1)
        self.assertEqual(ids_by_x[30], 2)

    def test_unified_frame_pipeline_eliminates_runner_duplication_and_records_image_confidence(self):
        self.assertTrue(
            (REPO_ROOT / "face_analysis/runners/pipeline.py").is_file(),
            "Unified FrameAnalysisPipeline must exist so image/video/camera share one loop",
        )
        vid_lines = len((REPO_ROOT / "face_analysis/runners/video_runner.py").read_text(encoding="utf-8").splitlines())
        cam_lines = len((REPO_ROOT / "face_analysis/runners/camera_runner.py").read_text(encoding="utf-8").splitlines())
        self.assertLess(vid_lines, 70, "video_runner.py must delegate to unified stream pipeline instead of duplicating loop")
        self.assertLess(cam_lines, 70, "camera_runner.py must delegate to unified stream pipeline instead of duplicating loop")

        # Verify unified pipeline records emotion_conf in image mode too
        fake_cv2 = types.ModuleType("cv2")
        fake_cv2.COLOR_BGR2RGB = 4
        fake_cv2.FONT_HERSHEY_SIMPLEX = 0
        fake_cv2.cvtColor = lambda arr, code: arr
        fake_cv2.rectangle = lambda *a, **k: None
        fake_cv2.putText = lambda *a, **k: None
        fake_cv2.imread = lambda path: np.full((120, 160, 3), 128, dtype=np.uint8)
        fake_cv2.imwrite = lambda path, img: True

        fake_torch = types.ModuleType("torch")
        fake_torch.stack = lambda items: np.stack(items, axis=0)

        class DummyTensorWrap:
            def __init__(self, arr):
                self._arr = np.asarray(arr, dtype=np.float32)

            def cpu(self):
                return self

            def numpy(self):
                return self._arr

        class DummyYolo:
            def predict(self, frame, conf=0.5, verbose=False):
                boxes = types.SimpleNamespace(
                    xyxy=DummyTensorWrap([[10, 15, 70, 85]]),
                    conf=DummyTensorWrap([0.92]),
                )
                return [types.SimpleNamespace(boxes=boxes)]

        class DummyEvalModel:
            def eval(self):
                return self

        fake_emo_pred = types.ModuleType("emotion.predict")
        fake_emo_pred.predict_batch_emotion = lambda m, t, idx_map: (
            ["happy"],
            [0.9125],
            np.array([[0.01, 0.01, 0.9125, 0.03, 0.02, 0.0175]], dtype=np.float32),
        )
        fake_gra_pred = types.ModuleType("gender_race_age.predict")
        fake_gra_pred.predict_batch_gra = lambda m, t: [
            {"gender": "Female", "race": "Latino_Hispanic", "age": "20-29"}
        ]

        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
            sys.modules,
            {
                "cv2": fake_cv2,
                "torch": fake_torch,
                "emotion.predict": fake_emo_pred,
                "gender_race_age.predict": fake_gra_pred,
            },
        ):
            for m in (
                "face_analysis.core.transforms",
                "face_analysis.core.visualize",
                "face_analysis.runners.pipeline",
                "face_analysis.runners.image_runner",
            ):
                sys.modules.pop(m, None)
            image_runner = importlib.import_module("face_analysis.runners.image_runner")

            class ArrayOut(np.ndarray):
                def to(self, dev):
                    return self

            ctx = {
                "device": "cpu",
                "cfg": types.SimpleNamespace(YOLO_CONF=0.5),
                "models": (
                    DummyYolo(),
                    DummyEvalModel(),
                    DummyEvalModel(),
                    {0: "angry", 1: "fear", 2: "happy", 3: "neutral", 4: "sad", 5: "surprise"},
                ),
                "emo_tf": lambda pil_img: np.zeros((1, 112, 112), dtype=np.float32).view(ArrayOut),
                "gra_tf": lambda pil_img: np.zeros((3, 112, 112), dtype=np.float32).view(ArrayOut),
            }
            def _fake_stack(items):
                return np.stack(items, axis=0).view(ArrayOut)

            fake_torch.stack = _fake_stack

            report = image_runner.run_image("dummy.jpg", tmp, ctx)
            csv_exists = (Path(tmp) / "people_summary.csv").is_file()
            result_img_exists = (Path(tmp) / "result_image.jpg")  # imwrite mocked

        self.assertIsNotNone(report)
        self.assertEqual(len(report.people), 1)
        self.assertAlmostEqual(report.people[0].mean_emotion_conf, 0.9125, places=4)
        self.assertEqual(report.people[0].race, "Latino_Hispanic")
        self.assertTrue(csv_exists)
        self.assertIsNotNone(result_img_exists)


if __name__ == "__main__":
    unittest.main()
