"""Tests for GazePacket and CalibrationProfile contracts (P-1 §6.1 & §6.3)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eyetrack.contracts import CalibrationProfile, GazeEvent, GazePacket  # noqa: E402


class TestContracts(unittest.TestCase):
    def test_gaze_packet_json_roundtrip(self) -> None:
        pkt = GazePacket(
            ts=1733040000123,
            seq=1042,
            theta_x=-4.82,
            theta_y=2.15,
            pupil_px=(312.4, 228.9),
            confidence=0.93,
            eye_open=True,
            event="fixation_start",
        )
        raw = json.loads(pkt.to_json())
        self.assertEqual(
            set(raw.keys()),
            {"ts", "seq", "theta_x", "theta_y", "pupil_px", "confidence", "eye_open", "event"},
        )
        restored = GazePacket.from_dict(raw)
        self.assertEqual(restored.ts, pkt.ts)
        self.assertEqual(restored.seq, pkt.seq)
        self.assertAlmostEqual(restored.theta_x, pkt.theta_x, places=3)
        self.assertAlmostEqual(restored.theta_y, pkt.theta_y, places=3)
        self.assertAlmostEqual(restored.pupil_px[0], pkt.pupil_px[0], places=2)
        self.assertAlmostEqual(restored.pupil_px[1], pkt.pupil_px[1], places=2)
        self.assertAlmostEqual(restored.confidence, pkt.confidence, places=3)
        self.assertTrue(restored.eye_open)
        self.assertEqual(restored.event, "fixation_start")

    def test_gaze_packet_binary_roundtrip_and_crc(self) -> None:
        events: list[GazeEvent] = [
            "none",
            "blink",
            "long_blink",
            "double_blink",
            "fixation_start",
            "fixation_end",
        ]
        for idx, ev in enumerate(events):
            pkt = GazePacket(
                ts=1733040000000 + idx,
                seq=idx + 1,
                theta_x=-12.5 + idx,
                theta_y=4.25 - idx,
                pupil_px=(150.5, 200.25),
                confidence=0.875,
                eye_open=(ev != "long_blink"),
                event=ev,
            )
            encoded = pkt.to_binary()
            decoded = GazePacket.from_binary(encoded)
            self.assertEqual(decoded.ts, pkt.ts)
            self.assertEqual(decoded.seq, pkt.seq)
            self.assertAlmostEqual(decoded.theta_x, pkt.theta_x, places=4)
            self.assertAlmostEqual(decoded.theta_y, pkt.theta_y, places=4)
            self.assertEqual(decoded.eye_open, pkt.eye_open)
            self.assertEqual(decoded.event, pkt.event)

        corrupted = bytearray(pkt.to_binary())
        corrupted[5] ^= 0xFF
        with self.assertRaises(ValueError):
            GazePacket.from_binary(bytes(corrupted))

    def test_calibration_profile_roundtrip(self) -> None:
        prof = CalibrationProfile(
            user_id="user_01",
            created="2026-12-01T10:00:00Z",
            screen={"width_px": 1920, "height_px": 1080},
            model="poly2",
            coefficients_x=[1.0, 2.0, 3.0, 0.1, 0.2, 0.3],
            coefficients_y=[4.0, 5.0, 6.0, 0.4, 0.5, 0.6],
            fit_error_px=12.5,
        )
        restored = CalibrationProfile.from_dict(json.loads(prof.to_json()))
        self.assertEqual(restored, prof)


if __name__ == "__main__":
    unittest.main()
