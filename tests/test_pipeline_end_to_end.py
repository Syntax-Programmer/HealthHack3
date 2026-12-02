"""End-to-end tests for zero-backlog buffering, independent FPS/resolution, and pipeline modes."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import time
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eyetrack.capture.base import AsyncCaptureRunner, LatestFrameSlot  # noqa: E402
from eyetrack.capture.synthetic import SyntheticEyeFrameSpec, SyntheticEyeSource, render_synthetic_eye_image  # noqa: E402
from eyetrack.config import TrackerConfig  # noqa: E402
from eyetrack.contracts import FramePacket  # noqa: E402
from eyetrack.pipeline.engine import EyeTrackingEngine  # noqa: E402
from eyetrack.vision.landmarks import (  # noqa: E402
    LEFT_EYE_CONTOUR_IDX,
    LEFT_EYE_INNER_IDX,
    LEFT_EYE_OUTER_IDX,
    PNP_LANDMARK_INDICES,
    RIGHT_EYE_CONTOUR_IDX,
    RIGHT_EYE_INNER_IDX,
    RIGHT_EYE_OUTER_IDX,
    extract_face_landmarks_from_array,
)


class _StubFaceTracker:
    """Deterministic stub mimicking MediaPipeFaceTracker output for binocular pipeline testing."""

    def __init__(self, pupil_dx_px: float = 0.0) -> None:
        self.calls = 0
        self.pupil_dx_px = pupil_dx_px
        self.last_input_shape: tuple[int, int] | None = None

    def open(self) -> None:
        return None

    def close(self) -> None:
        return None

    def detect(self, rgb_image, *, timestamp_mono_ns=None, target_width=None, target_height=None):
        self.calls += 1
        self.last_input_shape = (rgb_image.shape[1], rgb_image.shape[0])
        out_w = target_width or rgb_image.shape[1]
        out_h = target_height or rgb_image.shape[0]

        arr = np.zeros((478, 3), dtype=np.float32)

        def set_px(idx: int, x: float, y: float) -> None:
            arr[idx, 0] = x / float(out_w)
            arr[idx, 1] = y / float(out_h)

        # Right eye centered around (220, 200) at 640x480
        rcx, rcy = out_w * 0.35, out_h * 0.42
        lcx, lcy = out_w * 0.65, out_h * 0.42
        rx, ry = out_w * 0.045, out_h * 0.025

        for k, idx in enumerate(RIGHT_EYE_CONTOUR_IDX):
            ang = math.pi - (2.0 * math.pi * k / len(RIGHT_EYE_CONTOUR_IDX))
            set_px(idx, rcx + rx * math.cos(ang), rcy + ry * math.sin(ang))
        set_px(RIGHT_EYE_OUTER_IDX, rcx - rx, rcy)
        set_px(RIGHT_EYE_INNER_IDX, rcx + rx, rcy)

        for k, idx in enumerate(LEFT_EYE_CONTOUR_IDX):
            ang = math.pi - (2.0 * math.pi * k / len(LEFT_EYE_CONTOUR_IDX))
            set_px(idx, lcx + rx * math.cos(ang), lcy + ry * math.sin(ang))
        set_px(LEFT_EYE_INNER_IDX, lcx - rx, lcy)
        set_px(LEFT_EYE_OUTER_IDX, lcx + rx, lcy)

        # Iris center + 4 boundary points
        iris_r = out_w * 0.018
        for c_idx, ring, cx, cy in [
            (468, (469, 470, 471, 472), rcx + self.pupil_dx_px, rcy),
            (473, (474, 475, 476, 477), lcx + self.pupil_dx_px, lcy),
        ]:
            set_px(c_idx, cx, cy)
            for j, r_idx in enumerate(ring):
                ang = j * math.pi * 0.5
                set_px(r_idx, cx + iris_r * math.cos(ang), cy + iris_r * math.sin(ang))

        # Upright PnP points matching canonical geometry scaled nicely
        pnp_coords = {
            1: (out_w * 0.50, out_h * 0.52),
            168: (out_w * 0.50, out_h * 0.42),
            33: (rcx - rx, rcy),
            263: (lcx + rx, lcy),
            61: (out_w * 0.43, out_h * 0.68),
            291: (out_w * 0.57, out_h * 0.68),
            152: (out_w * 0.50, out_h * 0.80),
        }
        for idx in PNP_LANDMARK_INDICES:
            set_px(idx, *pnp_coords[idx])

        return extract_face_landmarks_from_array(arr, target_width=out_w, target_height=out_h)


class TestPipelineEndToEnd(unittest.TestCase):
    def test_latest_frame_slot_drops_stale_frames(self) -> None:
        slot = LatestFrameSlot()
        img = np.zeros((16, 16), dtype=np.uint8)
        for seq in range(1, 11):
            slot.publish(
                FramePacket(
                    seq=seq,
                    captured_epoch_ms=1000 + seq,
                    captured_mono_ns=seq * 1_000_000,
                    image=img,
                    is_monochrome=True,
                )
            )
        pkt = slot.wait_next(0, timeout_s=0.5)
        self.assertIsNotNone(pkt)
        assert pkt is not None
        self.assertEqual(pkt.seq, 10)
        pub, drop = slot.stats
        self.assertEqual(pub, 10)
        self.assertEqual(drop, 9)

    def test_async_capture_independent_acquisition_fps(self) -> None:
        src = SyntheticEyeSource(width=120, height=90, fps=120.0, max_frames=30, pace=True)
        runner = AsyncCaptureRunner(src, acquisition_fps=25.0)
        runner.start()
        seen = []
        last_seq = 0
        try:
            t0 = time.monotonic()
            while (time.monotonic() - t0) < 0.45:
                pkt = runner.slot.wait_next(last_seq, timeout_s=0.15)
                if pkt is None:
                    break
                last_seq = pkt.seq
                seen.append(pkt.seq)
        finally:
            runner.stop()
        # Acquisition throttling at 25 Hz over ~0.25s produces far fewer published frames than 120 Hz raw
        self.assertGreaterEqual(len(seen), 2)
        self.assertLessEqual(len(seen), 15)

    def test_wearable_monocular_end_to_end_pipeline_and_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            jsonl_out = Path(tmp) / "gaze.jsonl"
            cfg = TrackerConfig()
            cfg.camera.backend = "synthetic"
            cfg.camera.source = "synthetic"
            cfg.camera.width = 320
            cfg.camera.height = 240
            cfg.camera.fps = 120.0
            cfg.camera.monochrome = True
            cfg.processing.mode = "wearable_monocular"
            cfg.processing.width = 320
            cfg.processing.height = 240
            cfg.gaze.head_pose_compensation = False
            cfg.gaze.neutral_offset_v = 0.0
            cfg.transport.jsonl_path = str(jsonl_out)

            src = SyntheticEyeSource(width=320, height=240, fps=120.0, max_frames=25, pace=False)
            results = []
            with EyeTrackingEngine(cfg, source=src) as engine:
                for _, res in engine.iter_results(max_frames=20):
                    results.append(res)

            self.assertGreater(len(results), 0)
            lines = jsonl_out.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), len(results))
            first = json.loads(lines[0])
            self.assertIn("theta_x", first)
            self.assertIn("pupil_px", first)

    def test_binocular_pipeline_independent_resolution_and_landmark_interval(self) -> None:
        cfg = TrackerConfig()
        cfg.camera.width = 640
        cfg.camera.height = 480
        cfg.processing.mode = "binocular_mediapipe"
        cfg.processing.width = 320
        cfg.processing.height = 240
        cfg.processing.refine_on_full_res = True
        cfg.processing.landmark_interval = 2
        cfg.processing.pupil_backend = "hybrid"
        cfg.gaze.neutral_offset_v = 0.0

        stub = _StubFaceTracker(pupil_dx_px=-6.0)  # Shifted toward user's right (-x in raw image)

        # Render two clean eyes into a 640x480 frame matching stub positions
        frame = np.full((480, 640, 3), 185, dtype=np.uint8)
        eye_r = render_synthetic_eye_image(
            90, 60, SyntheticEyeFrameSpec(pupil_x=45 - 6.0, pupil_y=30.0, iris_radius=12.0, pupil_radius=5.0), monochrome=False, noise_std=0.5
        )
        eye_l = render_synthetic_eye_image(
            90, 60, SyntheticEyeFrameSpec(pupil_x=45 - 6.0, pupil_y=30.0, iris_radius=12.0, pupil_radius=5.0), monochrome=False, noise_std=0.5
        )
        rcx, rcy = int(640 * 0.35), int(480 * 0.42)
        lcx, lcy = int(640 * 0.65), int(480 * 0.42)
        frame[rcy - 30 : rcy + 30, rcx - 45 : rcx + 45] = eye_r
        frame[lcy - 30 : lcy + 30, lcx - 45 : lcx + 45] = eye_l

        with EyeTrackingEngine(cfg, face_tracker=stub) as engine:
            for seq in range(1, 5):
                pkt = FramePacket(
                    seq=seq,
                    captured_epoch_ms=1733040000000 + seq * 33,
                    captured_mono_ns=seq * 33_000_000,
                    image=frame,
                    is_monochrome=False,
                    source_fps=30.0,
                )
                res = engine.process_frame(pkt)
                self.assertTrue(res.packet.eye_open)
                self.assertFalse(res.occluded)
                self.assertGreater(res.packet.theta_x, 3.0)
                self.assertIsNotNone(res.right_eye)
                self.assertIsNotNone(res.left_eye)

        # landmark_interval=2 across 4 frames means MediaPipe stub ran exactly 2 times
        self.assertEqual(stub.calls, 2)
        # MediaPipe ran on downscaled 320x240 processing resolution while ROIs refined on 640x480
        self.assertEqual(stub.last_input_shape, (320, 240))


if __name__ == "__main__":
    unittest.main()
