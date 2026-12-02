"""OpenCV V4L2 / generic camera acquisition with configurable FOURCC, resolution, and FPS."""

from __future__ import annotations

import time
from typing import Any

import cv2

from eyetrack.capture.base import CameraSource, apply_frame_transforms
from eyetrack.config import CameraConfig
from eyetrack.contracts import FramePacket


def _decode_fourcc(fourcc_int: int) -> str:
    chars = [chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)]
    return "".join(c if 32 <= ord(c) < 127 else "?" for c in chars)


class OpenCVCameraSource(CameraSource):
    """Hardware camera source supporting V4L2 (/dev/videoN), MJPG, YUYV, and GREY formats."""

    def __init__(self, config: CameraConfig) -> None:
        self._cfg = config
        self._cap: cv2.VideoCapture | None = None
        self._seq = 0
        self._actual: dict[str, Any] = {}

    def open(self) -> None:
        source: int | str = self._cfg.source
        if isinstance(source, str) and source.isdigit():
            source = int(source)

        api_pref = cv2.CAP_V4L2 if self._cfg.backend == "v4l2" else cv2.CAP_ANY
        cap = cv2.VideoCapture(source, api_pref)
        if not cap.isOpened():
            raise RuntimeError(
                f"Unable to open camera source {self._cfg.source!r} with backend={self._cfg.backend!r}"
            )

        if self._cfg.buffer_size > 0:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, float(self._cfg.buffer_size))

        fmt = (self._cfg.pixel_format or "").upper()
        if len(fmt) == 4:
            cap.set(cv2.CAP_PROP_FOURCC, float(cv2.VideoWriter_fourcc(*fmt)))

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self._cfg.width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self._cfg.height))
        if self._cfg.fps > 0:
            cap.set(cv2.CAP_PROP_FPS, float(self._cfg.fps))

        # Verify negotiated properties without assuming requested values were granted
        actual_fourcc = _decode_fourcc(int(cap.get(cv2.CAP_PROP_FOURCC)))
        self._actual = {
            "source": self._cfg.source,
            "backend": self._cfg.backend,
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": float(cap.get(cv2.CAP_PROP_FPS)),
            "fourcc": actual_fourcc,
            "buffer_size": int(cap.get(cv2.CAP_PROP_BUFFERSIZE)),
        }
        self._cap = cap

    def read(self) -> FramePacket | None:
        if self._cap is None:
            raise RuntimeError("CameraSource is not open")
        ok, raw = self._cap.read()
        if not ok or raw is None:
            return None

        now_mono_ns = time.monotonic_ns()
        now_epoch_ms = int(time.time() * 1000)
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
            captured_epoch_ms=now_epoch_ms,
            captured_mono_ns=now_mono_ns,
            image=img,
            is_monochrome=is_mono,
        )

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def actual_properties(self) -> dict[str, Any]:
        return dict(self._actual)
