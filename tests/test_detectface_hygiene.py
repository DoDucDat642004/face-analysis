"""Offline AST, configuration, and repository artifact hygiene tests for DetectFace."""

from __future__ import annotations

import ast
import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MAX_TRACKED_FILE_BYTES = 50 * 1000 * 1000  # 50 MB ceiling for any tracked deployment artifact


class DetectFaceHygieneTests(unittest.TestCase):
    def test_all_python_files_parse_cleanly(self):
        py_files = sorted(p for p in REPO_ROOT.rglob("*.py") if ".git" not in p.parts and "__pycache__" not in p.parts)
        self.assertGreater(len(py_files), 0)
        for f in py_files:
            ast.parse(f.read_text(encoding="utf-8", errors="replace"), filename=str(f.relative_to(REPO_ROOT)))

    def test_config_uses_repo_anchored_model_paths_without_hardcoded_user_home(self):
        cfg = (REPO_ROOT / "face_analysis/config.py").read_text(encoding="utf-8")
        self.assertNotIn("/Users/", cfg)
        self.assertIn("yolo/model/", cfg)
        self.assertIn("emotion/model/", cfg)
        self.assertIn("gender_race_age/model/", cfg)

    def test_git_index_excludes_training_bloat_duplicate_zips_and_generated_outputs(self):
        if not (REPO_ROOT / ".git").exists():
            self.skipTest("Not inside a Git working tree")

        tracked = subprocess.check_output(["git", "ls-files"], cwd=REPO_ROOT, text=True).splitlines()
        oversized: list[str] = []
        forbidden_tracked: list[str] = []

        for rel in tracked:
            if rel.startswith("output/") or "__pycache__/" in rel or rel.endswith((".pyc", ".zip")):
                forbidden_tracked.append(rel)
            fp = REPO_ROOT / rel
            if fp.is_file() and fp.stat().st_size >= MAX_TRACKED_FILE_BYTES:
                oversized.append(f"{rel} ({fp.stat().st_size / 1_000_000:.2f} MB)")

        self.assertEqual(
            forbidden_tracked,
            [],
            f"Generated output, bytecode, or training archive zips must not be tracked in Git: {forbidden_tracked[:10]}",
        )
        self.assertEqual(
            oversized,
            [],
            f"Optimizer-bloated >=50 MB training checkpoints must not be tracked in Git: {oversized}",
        )

    def test_runtime_weights_are_embedded_zero_lfs_binaries(self):
        gitattributes = REPO_ROOT / ".gitattributes"
        if gitattributes.is_file():
            self.assertNotIn(
                "filter=lfs",
                gitattributes.read_text(encoding="utf-8"),
                ".gitattributes must not require Git LFS filters for embedded runtime weights",
            )

        expected_weights = {
            "emotion/model/model_emotion.pt": 15_000_000,
            "gender_race_age/model/model_gra.pt": 15_000_000,
            "yolo/model/yolo11n_openvino_model/yolo11n.bin": 8_000_000,
        }
        for rel_path, min_bytes in expected_weights.items():
            fp = REPO_ROOT / rel_path
            self.assertTrue(fp.is_file(), f"Missing embedded runtime artifact: {rel_path}")
            size = fp.stat().st_size
            self.assertGreaterEqual(size, min_bytes, f"{rel_path} looks truncated or is a 133B LFS pointer ({size} B)")
            self.assertLess(size, MAX_TRACKED_FILE_BYTES)
            with fp.open("rb") as fh:
                header = fh.read(64)
            self.assertFalse(
                header.startswith(b"version https://git-lfs.github.com/spec/v1"),
                f"{rel_path} is still a Git LFS text pointer instead of a real binary payload",
            )

    def test_notebooks_and_python_files_pass_antislop_ast_and_ruff_hygiene(self):
        import json
        import shutil

        violations: list[str] = []

        for py_file in sorted(
            p for p in REPO_ROOT.rglob("*.py") if ".git" not in p.parts and "__pycache__" not in p.parts
        ):
            rel = str(py_file.relative_to(REPO_ROOT))
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=rel)
            for node in ast.walk(tree):
                if isinstance(node, ast.ExceptHandler) and node.type is None:
                    violations.append(f"{rel}:{node.lineno}: bare except is prohibited")
                if (
                    isinstance(node, ast.Assign)
                    and isinstance(node.value, ast.Lambda)
                    and all(isinstance(t, ast.Name) for t in node.targets)
                ):
                    violations.append(f"{rel}:{node.lineno}: E731 assigned lambda is prohibited")

        for nb_file in sorted(p for p in REPO_ROOT.rglob("*.ipynb") if ".git" not in p.parts):
            rel = str(nb_file.relative_to(REPO_ROOT))
            nb = json.loads(nb_file.read_text(encoding="utf-8"))
            for cell_idx, cell in enumerate(nb.get("cells", []), start=1):
                if cell.get("cell_type") != "code":
                    continue
                lines = [
                    line
                    for line in "".join(cell.get("source", [])).splitlines()
                    if not line.lstrip().startswith(("!", "%"))
                ]
                src = "\n".join(lines)
                tree = ast.parse(src, filename=f"{rel}:cell_{cell_idx}")
                for node in ast.walk(tree):
                    if isinstance(node, ast.ExceptHandler) and node.type is None:
                        violations.append(f"{rel}:cell_{cell_idx}:{node.lineno}: bare except is prohibited")

        ruff_bin = shutil.which("ruff") or (
            "/opt/anaconda3/bin/ruff" if Path("/opt/anaconda3/bin/ruff").is_file() else None
        )
        if ruff_bin is not None:
            proc = subprocess.run(
                [ruff_bin, "check", "--output-format", "concise", "."],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                violations.extend(proc.stdout.strip().splitlines()[:20])

        self.assertEqual(violations, [], "Anti-slop / Ruff lint violations found:\n" + "\n".join(violations))

    def test_real_embedded_torchscript_models_run_end_to_end_image_and_video_pipeline(self):
        try:
            import cv2
            import numpy as np
            import torch
        except ImportError:
            self.skipTest("Real PyTorch/OpenCV runtime not installed in current interpreter")

        import tempfile
        import types

        from emotion.load_emotion_model import load_model as load_emotion_model
        from emotion.transforms_image import transforms_image as emo_tf
        from face_analysis.config import Config
        from face_analysis.core.device import get_device
        from face_analysis.core.labels import EMOTION_LABELS, GENDER_LABELS, RACE_LABELS
        from face_analysis.runners.image_runner import run_image
        from face_analysis.runners.video_runner import run_video
        from gender_race_age.load_gra_model import load_model as load_gra_model
        from gender_race_age.transform_image import transforms_image as gra_tf

        cfg = Config()
        device = get_device()
        emo_model, idx_to_label = load_emotion_model(
            path_emotion_model=cfg.EMOTION_MODEL,
            jit_model_path=cfg.EMOTION_JIT_MODEL,
            device=device,
        )
        gra_model = load_gra_model(
            path_gra_model=cfg.GRA_MODEL,
            script_path=cfg.GRA_JIT_MODEL,
            device=device,
        )
        self.assertIsNotNone(emo_model)
        self.assertIsNotNone(gra_model)

        sample_img = REPO_ROOT / "input/images/image.jpg"
        orig = cv2.imread(str(sample_img))
        self.assertIsNotNone(orig)
        h, w = orig.shape[:2]

        # Real face regions from input/images/image.jpg (1024x768 group photo)
        real_faces_xyxy = np.array(
            [
                [18.0, 255.0, 84.0, 335.0],
                [772.0, 315.0, 822.0, 378.0],
            ],
            dtype=np.float32,
        )

        class RealFaceBoxDetector:
            def __init__(self):
                self.step = 0

            def predict(self, frame, conf=0.5, verbose=False):
                shifted = real_faces_xyxy.copy()
                shifted[:, [0, 2]] += float(self.step * 2)
                self.step += 1
                boxes = types.SimpleNamespace(
                    xyxy=torch.tensor(shifted, dtype=torch.float32),
                    conf=torch.tensor([0.96, 0.94], dtype=torch.float32),
                )
                return [types.SimpleNamespace(boxes=boxes)]

        detector = RealFaceBoxDetector()
        ctx = {
            "device": device,
            "cfg": cfg,
            "models": (detector, emo_model, gra_model, idx_to_label),
            "emo_tf": emo_tf,
            "gra_tf": gra_tf,
        }

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            img_out = tmp_path / "img_out"
            img_report = run_image(str(sample_img), img_out, ctx)
            self.assertIsNotNone(img_report)
            self.assertEqual(len(img_report.people), 2)
            for person in img_report.people:
                self.assertIn(person.emotion, EMOTION_LABELS)
                self.assertIn(person.gender, GENDER_LABELS)
                self.assertIn(person.race, RACE_LABELS)
                self.assertGreater(person.mean_emotion_conf, 0.0)
                self.assertLessEqual(person.mean_emotion_conf, 1.0)
            self.assertTrue((img_out / "result_image.jpg").is_file())
            self.assertTrue((img_out / "people_summary.json").is_file())
            self.assertTrue((img_out / "emotion_race_heatmap.png").is_file())

            detector.step = 0
            vid_in = tmp_path / "real_pan.mp4"
            writer = cv2.VideoWriter(str(vid_in), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (w, h))
            for idx in range(6):
                mat = np.float32([[1, 0, idx * 2], [0, 1, 0]])
                writer.write(cv2.warpAffine(orig, mat, (w, h), borderMode=cv2.BORDER_REFLECT))
            writer.release()

            vid_out = tmp_path / "vid_out"
            vid_report = run_video(str(vid_in), vid_out, ctx, show=False)
            self.assertIsNotNone(vid_report)
            self.assertEqual(len(vid_report.people), 2)
            self.assertEqual([p.frames_seen for p in vid_report.people], [4, 4])
            self.assertTrue((vid_out / "result_video.mp4").is_file())
            self.assertTrue((vid_out / "emotion_timeline.png").is_file())


if __name__ == "__main__":
    unittest.main()
