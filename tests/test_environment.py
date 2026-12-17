"""Phase 00 checks that use neither a webcam nor a live API."""

from importlib import import_module, metadata
import os
from pathlib import Path
import subprocess
import sys
import unittest
from tempfile import TemporaryDirectory

import config


class BootstrapTests(unittest.TestCase):
    def test_python_version_and_local_virtual_environment(self) -> None:
        self.assertEqual(sys.version_info[:3], (3, 12, 5))
        self.assertEqual(Path(sys.prefix).resolve(), config.PROJECT_ROOT / ".venv")
        self.assertNotEqual(sys.prefix, sys.base_prefix)

    def test_configured_paths_and_directory_layout(self) -> None:
        from tools.asset_catalog import CATEGORIES

        self.assertEqual(config.MODEL_PATH.parent, config.PROJECT_ROOT / "assets/models")
        self.assertEqual(config.LOG_PATH.parent, config.PROJECT_ROOT / "logs")
        self.assertEqual(config.PLACEHOLDER_DIRECTORY, config.PROJECT_ROOT / "assets/placeholders")
        self.assertEqual(config.ARTWORK_DIRECTORY, config.PROJECT_ROOT / "assets/artwork")
        for category in ("albums", "movies", "cinematic", "fine_art", "anime", "gaming"):
            with self.subTest(category=category):
                self.assertIn(category, CATEGORIES)
        for folder in ("src", "tools", "tests"):
            with self.subTest(folder=folder):
                self.assertTrue((config.PROJECT_ROOT / folder).is_dir())

    def test_public_source_root_does_not_require_library_or_provider_directories(self) -> None:
        from src.artwork_inventory import load_inventory

        with TemporaryDirectory() as temporary_directory:
            inventory = load_inventory(Path(temporary_directory))
            self.assertEqual(inventory.eligible, ())
            self.assertEqual(inventory.originals, ())
            self.assertEqual(inventory.warnings, ())
            self.assertEqual(list(Path(temporary_directory).iterdir()), [])

    def test_entry_point_and_log_from_another_working_directory(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            result = subprocess.run(
                [sys.executable, str(config.PROJECT_ROOT / "main.py"), "--check"],
                cwd=temporary_directory,
                env={"SystemRoot": os.environ["SystemRoot"]},
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            )
        message = "CADRE / 35 | Configuration and logging ready."
        self.assertEqual(result.stdout.strip(), message)
        self.assertIn(message, config.LOG_PATH.read_text(encoding="utf-8").splitlines()[-1])


class DependencyTests(unittest.TestCase):
    def test_approved_dependency_imports(self) -> None:
        for module in ("cv2", "mediapipe", "numpy", "PIL.Image", "requests", "dotenv", "pytest"):
            with self.subTest(module=module):
                import_module(module)

    def test_desktop_opencv(self) -> None:
        cv2 = import_module("cv2")
        self.assertEqual(
            set(metadata.packages_distributions().get("cv2", [])), {"opencv-contrib-python"}
        )
        self.assertRegex(cv2.getBuildInformation(), r"(?m)^\s*GUI:\s+WIN32")
        self.assertTrue(callable(cv2.VideoCapture))

    def test_mediapipe_hand_landmarker_is_available(self) -> None:
        mediapipe = import_module("mediapipe")
        self.assertTrue(callable(mediapipe.tasks.vision.HandLandmarker))
