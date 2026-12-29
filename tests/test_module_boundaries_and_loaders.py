"""Behavioral module-boundary, offline-loader, and packaging tests for DetectFace."""

from __future__ import annotations

import ast
import builtins
import importlib
import inspect
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _extract_arg_names(args: ast.arguments) -> set[str]:
    names = {arg.arg for arg in args.posonlyargs + args.args + args.kwonlyargs}
    if args.vararg:
        names.add(args.vararg.arg)
    if args.kwarg:
        names.add(args.kwarg.arg)
    return names


def _record_import_bindings(node: ast.AST, defined: set[str], star_modules: list[str]) -> bool:
    if isinstance(node, ast.Import):
        defined.update((alias.asname or alias.name).split(".")[0] for alias in node.names)
        return True
    if isinstance(node, ast.ImportFrom):
        for alias in node.names:
            if alias.name == "*":
                star_modules.append(node.module or "")
            else:
                defined.add(alias.asname or alias.name)
        return True
    return False


def _record_scope_bindings(node: ast.AST, defined: set[str]) -> None:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        defined.add(node.name)
        defined.update(_extract_arg_names(node.args))
    elif isinstance(node, ast.ClassDef):
        defined.add(node.name)
    elif isinstance(node, ast.Lambda):
        defined.update(_extract_arg_names(node.args))
    elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
        defined.add(node.id)
    elif isinstance(node, ast.NamedExpr) and isinstance(node.target, ast.Name):
        defined.add(node.target.id)
    elif isinstance(node, ast.ExceptHandler) and node.name:
        defined.add(node.name)
    elif isinstance(node, ast.comprehension):
        defined.update(t.id for t in ast.walk(node.target) if isinstance(t, ast.Name))


def collect_undefined_and_star_imports(py_path: Path) -> tuple[list[str], list[str]]:
    source = py_path.read_text(encoding="utf-8", errors="replace")
    tree = ast.parse(source, filename=str(py_path))
    star_modules: list[str] = []
    defined = set(dir(builtins)) | {"__name__", "__file__", "__package__", "__doc__", "__annotations__"}

    for node in ast.walk(tree):
        if not _record_import_bindings(node, defined, star_modules):
            _record_scope_bindings(node, defined)

    used = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}
    return star_modules, sorted(used - defined)


class ModuleBoundariesAndLoadersTests(unittest.TestCase):
    def test_zero_star_imports_and_no_packages_barrels_or_duplicate_devices(self):
        self.assertFalse((REPO_ROOT / "emotion/packages.py").exists(), "emotion/packages.py barrel must be deleted")
        self.assertFalse(
            (REPO_ROOT / "gender_race_age/packages.py").exists(),
            "gender_race_age/packages.py barrel must be deleted",
        )
        self.assertFalse((REPO_ROOT / "emotion/device.py").exists(), "duplicate emotion/device.py must be consolidated")
        self.assertFalse(
            (REPO_ROOT / "gender_race_age/device.py").exists(),
            "duplicate gender_race_age/device.py must be consolidated",
        )

        for py_file in sorted(REPO_ROOT.rglob("*.py")):
            if ".git" in py_file.parts or "__pycache__" in py_file.parts:
                continue
            stars, _ = collect_undefined_and_star_imports(py_file)
            self.assertEqual(stars, [], f"Star import found in {py_file.relative_to(REPO_ROOT)}: {stars}")

    def test_zero_undefined_symbols_across_all_modules(self):
        for py_file in sorted(REPO_ROOT.rglob("*.py")):
            if ".git" in py_file.parts or "__pycache__" in py_file.parts:
                continue
            _, missing = collect_undefined_and_star_imports(py_file)
            self.assertEqual(missing, [], f"Undefined names in {py_file.relative_to(REPO_ROOT)}: {missing}")

    def test_shared_spatial_attention_not_duplicated_across_model_files(self):
        emo_src = (REPO_ROOT / "emotion/emotion_model.py").read_text(encoding="utf-8")
        gra_src = (REPO_ROOT / "gender_race_age/gra_model.py").read_text(encoding="utf-8")
        self.assertNotIn("class SpatialAttention", emo_src)
        self.assertNotIn("class SpatialAttention", gra_src)
        self.assertTrue((REPO_ROOT / "face_analysis/core/attention.py").is_file())

    def test_canonical_labels_module_and_race_normalization(self):
        labels = importlib.import_module("face_analysis.core.labels")
        self.assertEqual(labels.EMOTION_LABELS, ["angry", "fear", "happy", "neutral", "sad", "surprise"])
        self.assertEqual(labels.GENDER_LABELS, ["Male", "Female"])
        self.assertEqual(labels.RACE_LABELS, ["White", "Black", "Latino_Hispanic", "Asian", "Indian"])
        self.assertEqual(labels.IDX_TO_RACE[2], "Latino_Hispanic")
        self.assertEqual(labels.AGE_LABELS, ["0-9", "10-19", "20-29", "30-39", "40-59", "60+"])
        self.assertEqual(labels.normalize_race_label("Latino"), "Latino_Hispanic")
        self.assertEqual(labels.normalize_race_label("Latino_Hispanic"), "Latino_Hispanic")
        self.assertIsNone(labels.normalize_race_label(None))

    def test_emotion_loader_jit_fast_path_decoupled_from_56mb_checkpoint(self):
        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
        fake_torch.device = lambda name: f"device:{name}"

        class DummyJitModel:
            def to(self, dev):
                self.dev = dev
                return self

            def eval(self):
                self.evaluated = True
                return self

        jit_calls: list[str] = []
        fake_torch.load = mock.MagicMock(side_effect=AssertionError("torch.load must NOT run when JIT model exists"))
        fake_torch.jit = types.SimpleNamespace(
            load=lambda path, map_location=None: (jit_calls.append(str(path)) or DummyJitModel())
        )
        fake_nn = types.ModuleType("torch.nn")
        fake_nn.Module = object

        with tempfile.TemporaryDirectory() as tmp:
            jit_file = Path(tmp) / "model_emotion.pt"
            jit_file.write_bytes(b"jit-bytes")
            missing_ckpt = Path(tmp) / "best_emotion.pth"

            with mock.patch.dict(sys.modules, {"torch": fake_torch, "torch.nn": fake_nn}):
                for mod_name in ("face_analysis.core.device", "face_analysis.core.attention", "emotion.emotion_model", "emotion.load_emotion_model"):
                    sys.modules.pop(mod_name, None)
                loader = importlib.import_module("emotion.load_emotion_model")
                model, idx_to_label = loader.load_model(
                    path_emotion_model=str(missing_ckpt),
                    jit_model_path=str(jit_file),
                )

        self.assertIsNotNone(model)
        self.assertEqual(jit_calls, [str(jit_file)])
        self.assertEqual(idx_to_label, {0: "angry", 1: "fear", 2: "happy", 3: "neutral", 4: "sad", 5: "surprise"})

    def test_gra_loader_jit_fast_path_and_offline_backbone_default(self):
        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
        fake_torch.device = lambda name: f"device:{name}"
        fake_torch.load = mock.MagicMock(side_effect=AssertionError("torch.load must NOT run when JIT model exists"))

        class DummyGraJit:
            def to(self, dev):
                return self

            def eval(self):
                return self

        jit_calls: list[str] = []
        fake_torch.jit = types.SimpleNamespace(
            load=lambda path, map_location=None: (jit_calls.append(str(path)) or DummyGraJit())
        )
        fake_nn = types.ModuleType("torch.nn")
        fake_nn.Module = object

        fake_tv = types.ModuleType("torchvision")
        fake_tv_models = types.ModuleType("torchvision.models")
        fake_tv_models.EfficientNet_B0_Weights = types.SimpleNamespace(IMAGENET1K_V1="IMAGENET_DOWNLOAD")
        fake_tv_models.efficientnet_b0 = mock.MagicMock()

        with tempfile.TemporaryDirectory() as tmp:
            script_file = Path(tmp) / "model_gra.pt"
            script_file.write_bytes(b"gra-jit")
            missing_ckpt = Path(tmp) / "best_model.pt"

            with mock.patch.dict(
                sys.modules,
                {
                    "torch": fake_torch,
                    "torch.nn": fake_nn,
                    "torchvision": fake_tv,
                    "torchvision.models": fake_tv_models,
                },
            ):
                for mod_name in ("face_analysis.core.device", "face_analysis.core.attention", "gender_race_age.gra_model", "gender_race_age.load_gra_model"):
                    sys.modules.pop(mod_name, None)
                gra_mod = importlib.import_module("gender_race_age.gra_model")
                sig = inspect.signature(gra_mod.MultiTaskEfficientNetB0.__init__)
                self.assertIn("pretrained_backbone", sig.parameters)
                self.assertIs(sig.parameters["pretrained_backbone"].default, False)

                loader = importlib.import_module("gender_race_age.load_gra_model")
                model = loader.load_model(path_gra_model=str(missing_ckpt), script_path=str(script_file))

        self.assertIsNotNone(model)
        self.assertEqual(jit_calls, [str(script_file)])
        fake_tv_models.efficientnet_b0.assert_not_called()

    def test_load_torchscript_supports_pytorch_2_16_serialization_namespace(self):
        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
        fake_torch.device = lambda name: f"device:{name}"

        class DummyJitModel:
            def to(self, dev):
                return self

            def eval(self):
                return self

        calls: list[str] = []
        fake_torch.jit = types.SimpleNamespace(
            _serialization=types.SimpleNamespace(
                load=lambda path, map_location=None: (calls.append(str(path)) or DummyJitModel())
            )
        )
        fake_nn = types.ModuleType("torch.nn")
        fake_nn.Module = object
        fake_tv = types.ModuleType("torchvision")
        fake_tv_models = types.ModuleType("torchvision.models")
        fake_tv_models.EfficientNet_B0_Weights = types.SimpleNamespace(IMAGENET1K_V1="IMAGENET_DOWNLOAD")
        fake_tv_models.efficientnet_b0 = mock.MagicMock()

        with tempfile.TemporaryDirectory() as tmp:
            emo_jit = Path(tmp) / "model_emotion.pt"
            gra_jit = Path(tmp) / "model_gra.pt"
            emo_jit.write_bytes(b"emo")
            gra_jit.write_bytes(b"gra")

            with mock.patch.dict(
                sys.modules,
                {
                    "torch": fake_torch,
                    "torch.nn": fake_nn,
                    "torchvision": fake_tv,
                    "torchvision.models": fake_tv_models,
                },
            ):
                for mod_name in (
                    "face_analysis.core.device",
                    "face_analysis.core.attention",
                    "emotion.emotion_model",
                    "emotion.load_emotion_model",
                    "gender_race_age.gra_model",
                    "gender_race_age.load_gra_model",
                ):
                    sys.modules.pop(mod_name, None)

                emo_loader = importlib.import_module("emotion.load_emotion_model")
                gra_loader = importlib.import_module("gender_race_age.load_gra_model")
                emo_model, _ = emo_loader.load_model(jit_model_path=str(emo_jit))
                gra_model = gra_loader.load_model(script_path=str(gra_jit))

        self.assertIsNotNone(emo_model)
        self.assertIsNotNone(gra_model)
        self.assertEqual(calls, [str(emo_jit), str(gra_jit)])

    def test_requirements_txt_has_valid_packages_and_plugin_backends(self):
        req_text = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
        self.assertNotIn("skimage==0.0", req_text)
        self.assertNotIn("\nskimage", "\n" + req_text)
        self.assertIn("openvino", req_text)
        self.assertIn("xlsxwriter", req_text)
        self.assertIn("openpyxl", req_text)


if __name__ == "__main__":
    unittest.main()
