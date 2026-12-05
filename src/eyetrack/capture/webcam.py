"""Cross-platform local camera acquisition (Linux V4L2, macOS AVFoundation, Windows DSHOW/MSMF).

Also opens network streams through OpenCV's FFMPEG backend (RTSP etc.) via backend="url".
"""

from __future__ import annotations

import logging
import sys
import time
from typing import Any

import cv2

from eyetrack.capture.base import CameraSource, apply_frame_transforms
from eyetrack.config import CameraConfig
from eyetrack.contracts import FramePacket

logger = logging.getLogger(__name__)

# Config backend name -> OpenCV constant name. Looked up lazily so missing builds don't crash.
_API_CONSTANTS = {
    "v4l2": "CAP_V4L2",
    "avfoundation": "CAP_AVFOUNDATION",
    "dshow": "CAP_DSHOW",
    "msmf": "CAP_MSMF",
    "ffmpeg": "CAP_FFMPEG",
    "any": "CAP_ANY",
}


def native_api_order(platform: str | None = None) -> list[str]:
    """Preferred OpenCV capture APIs for a local webcam on the given OS, best first."""
    plat = platform or sys.platform
    if plat.startswith("linux"):
        return ["v4l2", "any"]
    if plat == "darwin":
        return ["avfoundation", "any"]
    if plat.startswith("win") or plat == "cygwin":
        # DirectShow opens fast and honours MJPG FOURCC; Media Foundation is the fallback.
        return ["dshow", "msmf", "any"]
    return ["any"]


def capture_api_candidates(backend: str, platform: str | None = None) -> list[tuple[str, int]]:
    """Resolve a config backend into an ordered list of (name, cv2 API id) to try."""
    plat = platform or sys.platform
    if backend in ("native", "auto"):
        names = native_api_order(plat)
    elif backend == "v4l2" and not plat.startswith("linux"):
        # Keep Linux-oriented configs usable on macOS/Windows laptops.
        names = native_api_order(plat)
    elif backend == "url":
        names = ["ffmpeg", "any"]
    elif backend in _API_CONSTANTS:
        names = [backend]
    else:
        raise ValueError(f"Backend {backend!r} is not an OpenCV capture backend")

    out: list[tuple[str, int]] = []
    for name in names:
        api_id = getattr(cv2, _API_CONSTANTS[name], None)
        if api_id is not None:
            out.append((name, int(api_id)))
    return out


def _decode_fourcc(fourcc_int: int) -> str:
    chars = [chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)]
    return "".join(c if 32 <= ord(c) < 127 else "?" for c in chars)


def _open_failure_hint(source: int | str, platform: str) -> str:
    if isinstance(source, str) and source.startswith("/dev/") and not platform.startswith("linux"):
        return " Device paths like /dev/video0 only exist on Linux; use a camera index such as 0."
    if platform == "darwin":
        return (
            " On macOS, grant Camera access to the app you run this from "
            "(System Settings > Privacy & Security > Camera), then fully restart that app."
        )
    if platform.startswith("win"):
        return (
            " On Windows, check Settings > Privacy & security > Camera ('Let desktop apps access "
            "your camera'), close other apps using the camera (Teams, Zoom, browser), "
            "or try another index (--source 1)."
        )
    if platform.startswith("linux"):
        return (
            " On Linux, check the device exists (ls /dev/video*) and that your user is in the "
            "'video' group."
        )
    return ""


class LocalCameraSource(CameraSource):
    """OpenCV VideoCapture source with OS-aware API selection and optional URL reconnects."""

    def __init__(self, config: CameraConfig, *, backend: str | None = None) -> None:
        self._cfg = config
        self._backend = backend or config.backend
        self._cap: cv2.VideoCapture | None = None
        self._seq = 0
        self._actual: dict[str, Any] = {}
        self._api_name = ""
        self._is_url = self._backend == "url"
        self._next_reconnect_mono = 0.0
        self._reconnects = 0

    def _source_value(self) -> int | str:
        source: int | str = self._cfg.source
        if isinstance(source, str) and source.strip().lstrip("-").isdigit():
            source = int(source.strip())
        return source

    def _try_open(self) -> cv2.VideoCapture:
        source = self._source_value()
        candidates = capture_api_candidates(self._backend)
        tried: list[str] = []
        for name, api_id in candidates:
            cap = cv2.VideoCapture(source, api_id)
            if cap.isOpened():
                self._api_name = name
                return cap
            cap.release()
            tried.append(name)
        raise RuntimeError(
            f"Unable to open camera source {self._cfg.source!r} (backend={self._backend!r}, "
            f"tried APIs {tried or ['<none available>']} on {sys.platform})."
            + ("" if self._is_url else _open_failure_hint(source, sys.platform))
        )

    def open(self) -> None:
        cap = self._try_open()

        if self._cfg.buffer_size > 0:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, float(self._cfg.buffer_size))

        if not self._is_url:
            # FOURCC must be set before resolution for DirectShow to honour MJPG.
            fmt = (self._cfg.pixel_format or "").upper()
            if len(fmt) == 4:
                cap.set(cv2.CAP_PROP_FOURCC, float(cv2.VideoWriter_fourcc(*fmt)))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self._cfg.width))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self._cfg.height))
            if self._cfg.fps > 0:
                cap.set(cv2.CAP_PROP_FPS, float(self._cfg.fps))

        # Verify negotiated properties without assuming requested values were granted
        self._actual = {
            "source": self._cfg.source,
            "backend": self._backend,
            "api": self._api_name,
            "platform": sys.platform,
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": float(cap.get(cv2.CAP_PROP_FPS)),
            "fourcc": _decode_fourcc(int(cap.get(cv2.CAP_PROP_FOURCC))),
            "buffer_size": int(cap.get(cv2.CAP_PROP_BUFFERSIZE)),
        }
        self._cap = cap

    def _maybe_reconnect(self) -> None:
        if not (self._is_url and self._cfg.reconnect):
            return
        now = time.monotonic()
        if now < self._next_reconnect_mono:
            time.sleep(min(0.05, self._next_reconnect_mono - now))
            return
        self._next_reconnect_mono = now + max(0.1, self._cfg.reconnect_delay_s)
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        try:
            self._cap = self._try_open()
            self._reconnects += 1
            self._actual["reconnects"] = self._reconnects
            logger.warning("Reconnected to stream %s", self._cfg.source)
        except RuntimeError as exc:
            logger.warning("Stream %s unavailable, retrying: %s", self._cfg.source, exc)

    def read(self) -> FramePacket | None:
        if self._cap is None:
            if self._is_url and self._cfg.reconnect:
                self._maybe_reconnect()
                return None
            raise RuntimeError("CameraSource is not open")
        ok, raw = self._cap.read()
        if not ok or raw is None:
            self._maybe_reconnect()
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
