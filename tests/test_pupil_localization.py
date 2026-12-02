"""Tests for sub-pixel hybrid pupil localization and wearable monocular eye tracking."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eyetrack.capture.synthetic import SyntheticEyeFrameSpec, render_synthetic_eye_image  # noqa: E402
from eyetrack.vision.landmarks import EyeLandmarks  # noqa: E402
from eyetrack.vision.pupil import HybridPupilLocalizer  # noqa: E402
from eyetrack.vision.wearable_eye import WearableMonocularEyeDetector  # noqa: E402


class TestPupilLocalization(unittest.TestCase):
    def _make_eye_landmarks(self, w: int, h: int, prior_x: float, prior_y: float) -> EyeLandmarks:
        cx, cy = w * 0.5, h * 0.5
        rx, ry = w * 0.36, h * 0.24
        angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        contour = np.column_stack([cx + rx * np.cos(angles), cy + ry * np.sin(angles)]).astype(np.float32)
        return EyeLandmarks(
            eye_id="right",
            inner_corner_px=(float(cx + rx), float(cy)),
            outer_corner_px=(float(cx - rx), float(cy)),
            contour_px=contour,
            iris_center_px=(prior_x, prior_y),
            iris_radius_px=24.0,
            ear=0.31,
        )

    def test_hybrid_localizer_recovers_true_pupil_under_biased_prior_and_glint(self) -> None:
        w, h = 240, 160
        true_px, true_py = 132.4, 77.6
        spec = SyntheticEyeFrameSpec(
            pupil_x=true_px,
            pupil_y=true_py,
            iris_radius=24.0,
            pupil_radius=9.5,
            eyelid_open=1.0,
            glint_offset=(4.0, -3.5),
        )
        img = render_synthetic_eye_image(w, h, spec, monochrome=True, noise_std=1.5)
        # Deliberately bias MediaPipe prior by 5px to verify Timm-Barth + dark-core pull
        eye_lm = self._make_eye_landmarks(w, h, prior_x=true_px - 5.0, prior_y=true_py + 2.0)

        classical = HybridPupilLocalizer(backend_mode="classical_only", kernel_accelerator="numpy")
        obs_c = classical.localize(img, eye_lm)
        self.assertTrue(obs_c.detected)
        err_c = float(np.hypot(obs_c.pupil_px[0] - true_px, obs_c.pupil_px[1] - true_py))
        self.assertLess(err_c, 1.5, f"Classical error too large: {err_c:.2f}px")

        hybrid = HybridPupilLocalizer(backend_mode="hybrid", kernel_accelerator="numpy")
        obs_h = hybrid.localize(img, eye_lm)
        self.assertTrue(obs_h.detected)
        err_h = float(np.hypot(obs_h.pupil_px[0] - true_px, obs_h.pupil_px[1] - true_py))
        self.assertLess(err_h, 2.0, f"Hybrid error too large: {err_h:.2f}px")
        self.assertGreater(obs_h.confidence, 0.45)

    def test_closed_eyelid_uses_closed_prior_and_low_confidence(self) -> None:
        w, h = 240, 160
        img = render_synthetic_eye_image(
            w, h, SyntheticEyeFrameSpec(pupil_x=120.0, pupil_y=80.0, eyelid_open=0.05), monochrome=True
        )
        eye_lm = self._make_eye_landmarks(w, h, 120.0, 80.0)
        eye_lm.ear = 0.11
        obs = HybridPupilLocalizer(backend_mode="hybrid").localize(img, eye_lm, ear_closed_hint=0.16)
        self.assertLess(obs.confidence, 0.25)
        self.assertEqual(obs.method, "eyelid_closed_prior")

    def test_wearable_monocular_detector_tracks_pupil_and_detects_occlusion(self) -> None:
        detector = WearableMonocularEyeDetector(glint_suppression=True)
        w, h = 320, 240
        for true_x, true_y in [(160.0, 120.0), (175.3, 114.2), (144.8, 126.4)]:
            img = render_synthetic_eye_image(
                w,
                h,
                SyntheticEyeFrameSpec(pupil_x=true_x, pupil_y=true_y, iris_radius=28.0, pupil_radius=11.0),
                monochrome=True,
                noise_std=1.5,
            )
            obs = detector.detect(img)
            self.assertTrue(obs.detected)
            self.assertFalse(obs.occluded)
            err = float(np.hypot(obs.pupil_px[0] - true_x, obs.pupil_px[1] - true_y))
            self.assertLess(err, 1.5, f"Wearable pupil error too large: {err:.2f}px")

        occ_img = render_synthetic_eye_image(
            w, h, SyntheticEyeFrameSpec(pupil_x=160.0, pupil_y=120.0, occluded=True), monochrome=True, noise_std=0.5
        )
        occ_obs = detector.detect(occ_img)
        self.assertFalse(occ_obs.detected)
        self.assertTrue(occ_obs.occluded)


if __name__ == "__main__":
    unittest.main()
