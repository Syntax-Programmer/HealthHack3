"""Tests for 3D head pose recovery, coordinate invariance, and relative gaze estimation."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eyetrack.config import GazeConfig  # noqa: E402
from eyetrack.contracts import EyeObservation, HeadPose  # noqa: E402
from eyetrack.gaze.estimator import GazeEstimator, compute_eye_socket_uv  # noqa: E402
from eyetrack.vision.head_pose import CANONICAL_FACE_3D_MM, HeadPoseEstimator  # noqa: E402


def _euler_to_R(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    y = math.radians(yaw_deg)
    p = math.radians(-pitch_deg)
    r = math.radians(roll_deg)
    Rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]], dtype=np.float64)
    Ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]], dtype=np.float64)
    Rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


class TestHeadPoseAndGaze(unittest.TestCase):
    def test_head_pose_recovers_exact_euler_angles_and_signs(self) -> None:
        w, h = 640, 480
        fx = 640.0
        K = np.array([[fx, 0, w * 0.5], [0, fx, h * 0.5], [0, 0, 1]], dtype=np.float64)
        dist = np.zeros((4, 1), dtype=np.float64)
        est = HeadPoseEstimator(focal_length_px=fx)

        for yaw_gt, pitch_gt, roll_gt in [
            (0.0, 0.0, 0.0),
            (18.0, 0.0, 0.0),
            (-15.0, 12.0, -7.0),
            (10.0, -14.0, 9.0),
        ]:
            R = _euler_to_R(yaw_gt, pitch_gt, roll_gt)
            rvec, _ = cv2.Rodrigues(R)
            tvec = np.array([[20.0], [-10.0], [550.0]], dtype=np.float64)
            pts_2d, _ = cv2.projectPoints(CANONICAL_FACE_3D_MM, rvec, tvec, K, dist)
            hp = est.estimate(pts_2d.reshape(-1, 2), image_width=w, image_height=h)
            self.assertTrue(hp.valid)
            self.assertAlmostEqual(hp.yaw_deg, yaw_gt, delta=0.5)
            self.assertAlmostEqual(hp.pitch_deg, pitch_gt, delta=0.5)
            self.assertAlmostEqual(hp.roll_deg, roll_gt, delta=0.5)

    def test_eye_socket_uv_sign_and_roll_scale_translation_invariance(self) -> None:
        # Subject right eye: outer=33 at image-left (200,200), inner=133 at image-right (260,200)
        # Subject left eye: inner=362 at image-left (340,200), outer=263 at image-right (400,200)
        # Looking to subject's RIGHT moves iris toward image-left (-x):
        right_obs = EyeObservation(
            eye_id="right",
            detected=True,
            inner_corner_px=(260.0, 200.0),
            outer_corner_px=(200.0, 200.0),
            pupil_px=(221.0, 194.0),  # 9px toward user's right, 6px up
            confidence=0.95,
        )
        left_obs = EyeObservation(
            eye_id="left",
            detected=True,
            inner_corner_px=(340.0, 200.0),
            outer_corner_px=(400.0, 200.0),
            pupil_px=(361.0, 194.0),  # 9px toward user's right, 6px up
            confidence=0.95,
        )
        ur, vr = compute_eye_socket_uv(right_obs)
        ul, vl = compute_eye_socket_uv(left_obs)
        self.assertAlmostEqual(ur, 0.15, places=5)
        self.assertAlmostEqual(vr, 0.10, places=5)
        self.assertAlmostEqual(ul, 0.15, places=5)
        self.assertAlmostEqual(vl, 0.10, places=5)

        # Now translate, scale 1.5x, and roll by 20 degrees: (u, v) must stay invariant!
        theta = math.radians(20.0)
        c, s = math.cos(theta), math.sin(theta)

        def xform(pt: tuple[float, float]) -> tuple[float, float]:
            x, y = pt[0] * 1.5, pt[1] * 1.5
            return (x * c - y * s + 120.0, x * s + y * c - 45.0)

        right_xf = EyeObservation(
            eye_id="right",
            detected=True,
            inner_corner_px=xform(right_obs.inner_corner_px),
            outer_corner_px=xform(right_obs.outer_corner_px),
            pupil_px=xform(right_obs.pupil_px),
            confidence=0.95,
        )
        ur2, vr2 = compute_eye_socket_uv(right_xf)
        self.assertAlmostEqual(ur2, ur, places=5)
        self.assertAlmostEqual(vr2, vr, places=5)

    def test_head_pose_compensation_stabilizes_gaze_during_head_turn(self) -> None:
        cfg = GazeConfig(
            head_pose_compensation=True,
            neutral_offset_u=0.0,
            neutral_offset_v=0.0,
            filter_type="none",
        )
        estimator = GazeEstimator(cfg)

        # User looks straight at screen while turning head +15 deg right:
        # Eyes counter-rotate -15 deg left inside eye socket.
        eye_yaw_rad = math.radians(-15.0)
        u_counter = (12.5 / 30.0) * math.sin(eye_yaw_rad)  # matches GazeEstimator physical inverse
        width = 60.0
        obs = EyeObservation(
            eye_id="right",
            detected=True,
            inner_corner_px=(260.0, 200.0),
            outer_corner_px=(200.0, 200.0),
            pupil_px=(230.0 - u_counter * width, 200.0),
            confidence=0.9,
        )
        hp = HeadPose(valid=True, yaw_deg=15.0, pitch_deg=0.0, roll_deg=0.0)
        est = estimator.estimate([obs], hp, timestamp_ns=1_000_000)
        self.assertAlmostEqual(est.eye_yaw_deg, -15.0, delta=0.2)
        self.assertAlmostEqual(est.theta_x, 0.0, delta=0.2)

    def test_single_eye_occlusion_falls_back_cleanly(self) -> None:
        cfg = GazeConfig(head_pose_compensation=False, neutral_offset_u=0.0, neutral_offset_v=0.0, filter_type="none")
        estimator = GazeEstimator(cfg)
        good = EyeObservation(
            eye_id="right",
            detected=True,
            inner_corner_px=(260.0, 200.0),
            outer_corner_px=(200.0, 200.0),
            pupil_px=(224.0, 200.0),
            confidence=0.9,
        )
        bad = EyeObservation(eye_id="left", detected=False, occluded=True, confidence=0.0)
        est = estimator.estimate([good, bad], None, timestamp_ns=1_000_000)
        self.assertGreater(est.theta_x, 5.0)
        self.assertGreater(est.confidence, 0.4)


if __name__ == "__main__":
    unittest.main()
