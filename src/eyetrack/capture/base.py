"""Abstract camera interface, zero-backlog latest-frame buffer, and async capture runner."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
import threading
import time
from typing import Any

import cv2
import numpy as np

from eyetrack.contracts import FramePacket


def apply_frame_transforms(
    frame: np.ndarray,
    *,
    flip_horizontal: bool = False,
    flip_vertical: bool = False,
    rotate_deg: int = 0,
    monochrome: bool = False,
) -> tuple[np.ndarray, bool]:
    """Apply physical sensor orientation corrections and optional monochrome conversion."""
    img = frame
    if rotate_deg == 90:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    elif rotate_deg == 180:
        img = cv2.rotate(img, cv2.ROTATE_180)
    elif rotate_deg == 270:
        img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)

    if flip_horizontal and flip_vertical:
        img = cv2.flip(img, -1)
    elif flip_horizontal:
        img = cv2.flip(img, 1)
    elif flip_vertical:
        img = cv2.flip(img, 0)

    is_mono = img.ndim == 2
    if monochrome and not is_mono:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        is_mono = True
    return img, is_mono


class CameraSource(ABC):
    """Abstract frame source implemented by V4L2/OpenCV, video files, and synthetic generators."""

    @abstractmethod
    def open(self) -> None:
        """Open the underlying camera device or stream."""

    @abstractmethod
    def read(self) -> FramePacket | None:
        """Read the next frame synchronously, returning None on EOF or transient timeout."""

    @abstractmethod
    def close(self) -> None:
        """Release camera resources."""

    def actual_properties(self) -> dict[str, Any]:
        """Return negotiated resolution, FPS, and pixel format metadata."""
        return {}


class LatestFrameSlot:
    """Thread-safe single-slot buffer that always drops stale unread frames to minimize latency."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._latest: FramePacket | None = None
        self._unread: bool = False
        self._published_count: int = 0
        self._dropped_count: int = 0
        self._closed: bool = False
        self._error: BaseException | None = None

    def publish(self, packet: FramePacket) -> None:
        with self._cond:
            if self._unread and self._latest is not None:
                self._dropped_count += 1
            self._latest = packet
            self._unread = True
            self._published_count += 1
            self._cond.notify_all()

    def set_error(self, exc: BaseException) -> None:
        with self._cond:
            self._error = exc
            self._closed = True
            self._cond.notify_all()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    def wait_next(self, last_seq: int, timeout_s: float = 0.5) -> FramePacket | None:
        """Wait until a frame with seq > last_seq is available, or return None on timeout/close."""
        deadline = time.monotonic() + timeout_s
        with self._cond:
            while True:
                if self._error is not None:
                    raise RuntimeError("Capture worker failed") from self._error
                if self._latest is not None and self._latest.seq > last_seq:
                    pkt = self._latest
                    self._unread = False
                    return pkt
                if self._closed:
                    return None
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._cond.wait(timeout=remaining)

    def get_latest_nowait(self) -> FramePacket | None:
        with self._cond:
            if self._error is not None:
                raise RuntimeError("Capture worker failed") from self._error
            self._unread = False
            return self._latest

    @property
    def closed(self) -> bool:
        with self._cond:
            return self._closed

    @property
    def stats(self) -> tuple[int, int]:
        with self._cond:
            return self._published_count, self._dropped_count


class AsyncCaptureRunner:
    """Dedicated capture thread draining camera buffers and pacing configurable acquisition FPS."""

    def __init__(self, source: CameraSource, acquisition_fps: float = 0.0) -> None:
        self._source = source
        self._acquisition_fps = max(0.0, float(acquisition_fps))
        self._slot = LatestFrameSlot()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._capture_timestamps: deque[int] = deque(maxlen=60)
        self._fps_lock = threading.Lock()
        self._measured_fps = 0.0

    @property
    def slot(self) -> LatestFrameSlot:
        return self._slot

    @property
    def measured_fps(self) -> float:
        with self._fps_lock:
            return self._measured_fps

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._source.open()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="eyetrack-capture", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._slot.close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._source.close()

    def _run(self) -> None:
        min_publish_ns = (
            int(1_000_000_000 / self._acquisition_fps) if self._acquisition_fps > 0.0 else 0
        )
        last_publish_ns = 0
        try:
            while not self._stop_event.is_set():
                packet = self._source.read()
                if packet is None:
                    # EOF on file/synthetic or transient read miss
                    if isinstance(self._source, CameraSource) and getattr(
                        self._source, "stop_on_none", False
                    ):
                        break
                    time.sleep(0.002)
                    continue

                now_ns = packet.captured_mono_ns
                with self._fps_lock:
                    self._capture_timestamps.append(now_ns)
                    if len(self._capture_timestamps) >= 2:
                        span_ns = self._capture_timestamps[-1] - self._capture_timestamps[0]
                        if span_ns > 0:
                            self._measured_fps = (
                                (len(self._capture_timestamps) - 1) * 1_000_000_000.0 / span_ns
                            )
                            packet.source_fps = self._measured_fps

                if min_publish_ns > 0 and last_publish_ns != 0:
                    if (now_ns - last_publish_ns) < min_publish_ns:
                        # Hardware buffer was drained, skip publishing until acquisition_fps slot
                        continue
                last_publish_ns = now_ns
                self._slot.publish(packet)
        except BaseException as exc:  # pragma: no cover - defensive worker guard
            self._slot.set_error(exc)
        finally:
            self._slot.close()
