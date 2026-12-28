from __future__ import annotations

import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE_TREES = ("teleoperation", "data_collection", "shared", "scripts", "tests")


def product_paths():
    """Yield product source files only; installed environments are runtime state."""
    for name in SOURCE_TREES:
        tree = ROOT / name
        if tree.exists():
            yield from tree.rglob("*")


class TeleoperationPackageTests(unittest.TestCase):
    def test_upstream_identity(self):
        manifest = json.loads((ROOT / "SOURCE_MANIFEST.json").read_text(encoding="utf-8"))
        entry = ROOT / "teleoperation/upstream/stararm102_lumos_teleop.py"
        self.assertEqual(
            hashlib.sha256(entry.read_bytes()).hexdigest(),
            manifest["teleoperation"]["upstream_entry_sha256"],
        )

    def test_product_mapping_is_explicit(self):
        source = (ROOT / "teleoperation/product_entry.py").read_text(encoding="utf-8")
        self.assertIn("PROJECT_JOINT_SIGNS = (-1.0, 1.0, 1.0, 1.0, 1.0, -1.0)", source)

    def test_no_s100_absolute_runtime_path(self):
        for path in product_paths():
            if path.resolve() == Path(__file__).resolve():
                continue
            if not path.is_file() or path.suffix in {".so", ".pyc", ".docx", ".gz"}:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            self.assertNotIn("/home/sunrise/hxy", text, str(path))

    def test_runtime_artifacts_are_excluded_from_product(self):
        rules = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        for required in (".venvs/", ".cache/", "var/", "__pycache__/", "*.py[cod]"):
            self.assertIn(required, rules)

    def test_module_boundaries_exist(self):
        for name in ("teleoperation", "data_collection", "shared"):
            self.assertTrue((ROOT / name).is_dir(), name)

    def test_sdk_runtime_links_are_rebuilt_by_all_control_modules(self):
        helper = (ROOT / "scripts/sdk_runtime.sh").read_text(encoding="utf-8")
        for library in (
            "liborocos-kdl.so.1.4",
            "libtinyxml2.so.6",
            "libyaml-cpp.so.0.6",
        ):
            self.assertIn(library, helper)
        self.assertIn("ensure_lumos_sdk_runtime", helper)
        for relative in (
            "teleoperation/scripts/common.sh",
            "data_collection/scripts/common.sh",
            "inference_control/scripts/common.sh",
        ):
            source = (ROOT / relative).read_text(encoding="utf-8")
            self.assertIn('source "$PROJECT_ROOT/scripts/sdk_runtime.sh"', source, relative)
            self.assertIn('ensure_lumos_sdk_runtime "$PROJECT_ROOT"', source, relative)

    def test_field_calibration_can_be_activated_with_backup(self):
        path = ROOT / "teleoperation/scripts/activate_calibration.py"
        spec = importlib.util.spec_from_file_location("activate_calibration", path)
        module = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        spec.loader.exec_module(module)
        factory = json.loads((ROOT / "teleoperation/config/calibration.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            active = directory / "active.json"
            source = directory / "new.json"
            history = directory / "history"
            active.write_text(json.dumps(factory), encoding="utf-8")
            updated = dict(factory)
            updated["leader_port"] = "/dev/ttyS1"
            source.write_text(json.dumps(updated), encoding="utf-8")
            digest, backup = module.activate(source, active, history)
            self.assertEqual(json.loads(active.read_text(encoding="utf-8"))["leader_port"], "/dev/ttyS1")
            self.assertIsNotNone(backup)
            self.assertTrue(backup.is_file())
            self.assertEqual(json.loads((history / "active.json").read_text(encoding="utf-8"))["sha256"], digest)

    def test_invalid_field_calibration_is_rejected(self):
        path = ROOT / "teleoperation/scripts/activate_calibration.py"
        spec = importlib.util.spec_from_file_location("activate_calibration_invalid", path)
        module = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory:
            invalid = Path(directory) / "invalid.json"
            invalid.write_text(json.dumps({"format_version": 1}), encoding="utf-8")
            with self.assertRaises(ValueError):
                module.validate_calibration(invalid)


if __name__ == "__main__":
    unittest.main()
