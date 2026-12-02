"""Tests for temporal filters, blink/long-blink/double-blink/occlusion, and fixation detection."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eyetrack.config import EventsConfig  # noqa: E402
from eyetrack.contracts import EyeObservation  # noqa: E402
from eyetrack.gaze.events import BlinkAndOcclusionDetector, FixationDetector  # noqa: E402
from eyetrack.gaze.filters import EMAFilter2D, KalmanFilter2D, OneEuroFilter2D  # noqa: E402


class TestFiltersAndEvents(unittest.TestCase):
    def test_filters_reduce_stationary_jitter_and_track_step(self) -> None:
        rng = np.random.default_rng(7)
        for flt in [
            OneEuroFilter2D(min_cutoff=1.0, beta=0.05),
            EMAFilter2D(alpha=0.3),
            KalmanFilter2D(process_noise=0.05, measurement_noise=0.4),
        ]:
            raw_vals = []
            filt_vals = []
            ts = 1_000_000_000
            for _ in range(40):
                nx = float(rng.normal(0.0, 1.5))
                ny = float(rng.normal(0.0, 1.5))
                raw_vals.append(nx)
                fx, _ = flt.filter(nx, ny, ts)
                filt_vals.append(fx)
                ts += 33_333_333
            self.assertLess(np.std(filt_vals[5:]), np.std(raw_vals[5:]))

            # Step jump to +20 deg
            for _ in range(25):
                fx, _ = flt.filter(20.0, -10.0, ts)
                ts += 33_333_333
            self.assertGreater(fx, 18.0)

    def _obs(self, ear: float, conf: float = 0.9) -> list[EyeObservation]:
        return [
            EyeObservation(eye_id="right", detected=True, ear=ear, confidence=conf),
            EyeObservation(eye_id="left", detected=True, ear=ear, confidence=conf),
        ]

    def test_blink_long_blink_double_blink_and_occlusion_suppression(self) -> None:
        cfg = EventsConfig(
            min_blink_ms=50.0,
            long_blink_ms=500.0,
            double_blink_window_ms=400.0,
            occlusion_hold_frames=2,
        )
        det = BlinkAndOcclusionDetector(cfg)
        ts = 0
        dt_ns = 30_000_000  # 30ms (~33Hz)

        # Establish open baseline
        for _ in range(10):
            ts += dt_ns
            eye_open, occ, _, ev = det.update(self._obs(0.30), face_detected=True, timestamp_ns=ts)
            self.assertTrue(eye_open)
            self.assertFalse(occ)
            self.assertEqual(ev, "none")

        # Short blink (150ms closed -> reopen)
        for _ in range(5):
            ts += dt_ns
            eye_open, _, _, _ = det.update(self._obs(0.10), face_detected=True, timestamp_ns=ts)
            self.assertFalse(eye_open)
        ts += dt_ns
        eye_open, _, _, ev = det.update(self._obs(0.30), face_detected=True, timestamp_ns=ts)
        self.assertTrue(eye_open)
        self.assertEqual(ev, "blink")

        # Second short blink within 400ms -> double_blink
        for _ in range(3):
            ts += dt_ns
            det.update(self._obs(0.30), face_detected=True, timestamp_ns=ts)
        for _ in range(4):
            ts += dt_ns
            det.update(self._obs(0.10), face_detected=True, timestamp_ns=ts)
        ts += dt_ns
        _, _, _, ev = det.update(self._obs(0.30), face_detected=True, timestamp_ns=ts)
        self.assertEqual(ev, "double_blink")

        # Long blink (>= 500ms) -> fires once at threshold, NOT again on reopen
        long_events = []
        for _ in range(20):  # 600ms
            ts += dt_ns
            _, _, _, ev = det.update(self._obs(0.10), face_detected=True, timestamp_ns=ts)
            if ev != "none":
                long_events.append(ev)
        ts += dt_ns
        _, _, _, reopen_ev = det.update(self._obs(0.30), face_detected=True, timestamp_ns=ts)
        self.assertEqual(long_events, ["long_blink"])
        self.assertEqual(reopen_ev, "none")

        # Occlusion during closure must NOT trigger false blink when face disappears
        for _ in range(3):
            ts += dt_ns
            det.update(self._obs(0.10), face_detected=True, timestamp_ns=ts)
        for _ in range(4):
            ts += dt_ns
            _, occ, _, ev = det.update([], face_detected=False, timestamp_ns=ts)
            self.assertTrue(occ)
            self.assertEqual(ev, "none")
        ts += dt_ns
        _, occ, _, ev = det.update(self._obs(0.30), face_detected=True, timestamp_ns=ts)
        self.assertFalse(occ)
        self.assertEqual(ev, "none")

    def test_fixation_detector_start_and_end(self) -> None:
        det = FixationDetector(EventsConfig(fixation_dispersion_deg=1.5, fixation_min_duration_ms=150.0))
        ts = 0
        events = []
        for i in range(10):
            ts += 30_000_000
            ev = det.update(2.0 + 0.1 * (i % 2), -1.0, timestamp_ns=ts, eye_open=True, occluded=False)
            if ev != "none":
                events.append(ev)
        self.assertEqual(events, ["fixation_start"])
        self.assertTrue(det.is_fixating)

        # Saccade away
        ts += 30_000_000
        ev_end = det.update(14.0, 5.0, timestamp_ns=ts, eye_open=True, occluded=False)
        self.assertEqual(ev_end, "fixation_end")
        self.assertFalse(det.is_fixating)


if __name__ == "__main__":
    unittest.main()
