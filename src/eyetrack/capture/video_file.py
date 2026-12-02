"""Deterministic video-file frame source for offline replay and benchmarking."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import cv2

from eyetrack.capture.base import CameraSource, apply_frame_transforms
from eyetrack.config import CameraConfig
from eyetrack.contracts import FramePacket


class VideoFileSource(CameraSource):
    """Reads frames from a video file with optional real-time FPS pacing or max-speed replay."""

    def __init__(
        self,
        config: CameraConfig,
        *,
        loop: bool = False,
        pace_to_fps: bool = True,
    ) -> None:
        self._cfg = config
        self._loop = loop
        self._pace_to_fps = pace_to_fps
        self.stop_on_none = not loop
        self._cap: cv2.VideoCapture | None = None
        self._seq = 0
        self._last_read_ns = 0
        self._actual: dict[str, Any] = {}

    def open(self) -> None:
        path = Path(str(self._cfg.source))
        if not path.exists():
            raise FileNotFoundError(f"Video source not found: {path}")
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video file: {path}")
        file_fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        target_fps = float(self._cfg.fps) if self._cfg.fps > 0 else file_fps
        self._actual = {
            "source": str(path),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": target_fps,
            "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        }
        self._cap = cap
        self._last_read_ns = 0

    def read(self) -> FramePacket | None:
        if self._cap is None:
            raise RuntimeError("VideoFileSource is not open")

        if self._pace_to_fps and self._actual.get("fps", 0.0) > 0.0 and self._last_read_ns > 0:
            period_s = 1.0 / float(self._actual["fps"])
            elapsed_s = (time.monotonic_ns() - self._last_read_ns) / 1e9
            if elapsed_s < period_s:
                time.sleep(period_s - elapsed_s)

        ok, raw = self._cap.read()
        if not ok or raw is None:
            if self._loop:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, raw = self._cap.read()
            if not ok or raw is None:
                return None

        self._last_read_ns = time.monotonic_ns()
        self._seq += 1
        img, is_mono = apply_frame_transforms(
            raw,
            flip_horizontal=self._cfg.flip_horizontal,
            flip_vertical=self._cfg.flip_vertical,
            rotate_deg=self._cfg.rotate_deg,
            monochrome=self._cfg.monochrome,
        )
        return FramePacket(
            seq=self._seq,
            captured_epoch_ms=int(time.time() * 1000),
            captured_mono_ns=self._last_read_ns,
            image=img,
            is_monochrome=is_mono,
            source_fps=float(self._actual.get("fps", 0.0)),
        )

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def actual_properties(self) -> dict[str, Any]:
        return dict(self._actual)
