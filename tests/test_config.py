"""Tests for TOML/JSON configuration loading and validation."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eyetrack.config import config_from_dict, load_config  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class TestConfig(unittest.TestCase):
    def test_load_bundled_toml_configs(self) -> None:
        webcam_cfg = load_config(ROOT / "configs" / "default_webcam.toml")
        self.assertEqual(webcam_cfg.camera.width, 640)
        self.assertEqual(webcam_cfg.camera.height, 480)
        self.assertEqual(webcam_cfg.camera.pixel_format, "MJPG")
        self.assertEqual(webcam_cfg.processing.mode, "binocular_mediapipe")

        uno_cfg = load_config(ROOT / "configs" / "uno_q_ir_60fps.toml")
        self.assertEqual(uno_cfg.camera.width, 640)
        self.assertEqual(uno_cfg.processing.width, 320)
        self.assertEqual(uno_cfg.processing.height, 240)
        self.assertEqual(uno_cfg.processing.landmark_interval, 2)
        self.assertEqual(uno_cfg.processing.target_fps, 60.0)

        wearable_cfg = load_config(ROOT / "configs" / "wearable_monocular.toml")
        self.assertEqual(wearable_cfg.processing.mode, "wearable_monocular")
        self.assertFalse(wearable_cfg.gaze.head_pose_compensation)

    def test_load_json_and_validation_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "cfg.json"
            p.write_text('{"camera": {"width": 1280, "height": 720, "rotate_deg": 90}}', encoding="utf-8")
            cfg = load_config(p)
            self.assertEqual(cfg.camera.width, 1280)
            self.assertEqual(cfg.camera.rotate_deg, 90)

        with self.assertRaises(ValueError):
            config_from_dict({"camera": {"rotate_deg": 45}})
        with self.assertRaises(ValueError):
            config_from_dict({"unknown_section": {}})
        with self.assertRaises(ValueError):
            config_from_dict({"events": {"ear_close_ratio": 0.9, "ear_open_ratio": 0.7}})


if __name__ == "__main__":
    unittest.main()
