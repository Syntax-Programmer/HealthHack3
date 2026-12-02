"""Tests for 5/9-point polynomial calibration fitting, un-standardization, and JSON I/O."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eyetrack.gaze.calibration import CalibrationModel, generate_calibration_targets  # noqa: E402


class TestCalibration(unittest.TestCase):
    def test_poly2_fit_and_save_load_roundtrip(self) -> None:
        w, h = 1920, 1080
        targets_norm = generate_calibration_targets(points=9, margin=0.1)
        screen_targets = [(nx * w, ny * h) for nx, ny in targets_norm]

        # Generate non-linear gaze angles inverting roughly onto screen targets
        gaze_samples = []
        for sx, sy in screen_targets:
            nx = (sx / w) - 0.5
            ny = (sy / h) - 0.5
            tx = 35.0 * nx + 1.5 * nx * ny + 2.0
            ty = -25.0 * ny + 1.2 * (nx**2) - 1.0
            gaze_samples.append((tx, ty))

        cal = CalibrationModel.fit(
            gaze_samples,
            screen_targets,
            screen_width_px=w,
            screen_height_px=h,
            user_id="alice",
            model="poly2",
            ridge_alpha=1e-6,
        )
        self.assertLess(cal.profile.fit_error_px, 2.0)
        self.assertEqual(len(cal.profile.coefficients_x), 6)
        self.assertEqual(len(cal.profile.coefficients_y), 6)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "alice.json"
            cal.save(path)
            loaded = CalibrationModel.load(path)
            for (tx, ty), (sx, sy) in zip(gaze_samples, screen_targets):
                px, py = loaded.predict(tx, ty)
                self.assertAlmostEqual(px, sx, delta=3.0)
                self.assertAlmostEqual(py, sy, delta=3.0)

        # Verify raw coefficients match P-1 §6.3 polynomial evaluation directly
        tx, ty = gaze_samples[3]
        feats = np.array([1.0, tx, ty, tx * tx, tx * ty, ty * ty])
        raw_px = float(np.dot(feats, loaded.profile.coefficients_x))
        pred_px, _ = loaded.predict(tx, ty)
        self.assertAlmostEqual(raw_px, pred_px, delta=1e-3)


if __name__ == "__main__":
    unittest.main()
