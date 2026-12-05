"""Network camera sources: ESP32-CAM / generic HTTP MJPEG streams and HTTP JPEG snapshots.

The ESP32 ``CameraWebServer`` example (and most ESP32-CAM firmwares) serve:
  * ``http://<ip>:81/stream``  multipart/x-mixed-replace MJPEG stream
  * ``http://<ip>/capture``    single JPEG snapshot

Only the Python standard library is used for HTTP, so this works identically on Linux,
macOS, and Windows.
"""

from __future__ import annotations

import http.client
import logging
import re
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

import cv2
import numpy as np

from eyetrack.capture.base import CameraSource, apply_frame_transforms
from eyetrack.config import CameraConfig
from eyetrack.contracts import FramePacket

logger = logging.getLogger(__name__)

ESP32_STREAM_PORT = 81
ESP32_STREAM_PATH = "/stream"
ESP32_SNAPSHOT_PATH = "/capture"

_SOI = b"\xff\xd8"
_EOI = b"\xff\xd9"
_CONTENT_LENGTH_RE = re.compile(rb"content-length\s*:\s*(\d+)", re.IGNORECASE)
_BARE_HOST_RE = re.compile(
    r"^(?:\d{1,3}(?:\.\d{1,3}){3}|[A-Za-z0-9][A-Za-z0-9\-]*(?:\.[A-Za-z0-9\-]+)*\.local)(?::\d{1,5})?$"
)

_NETWORK_ERRORS = (OSError, http.client.HTTPException, ValueError)


def is_bare_host(source: str) -> bool:
    """True for ``192.168.4.1``, ``192.168.4.1:81`` or ``esp32cam.local`` style sources."""
    return bool(_BARE_HOST_RE.match(source.strip()))


def esp32_stream_url(source: str) -> str:
    """Expand an ESP32 address into its MJPEG stream URL.

    ``192.168.4.1`` -> ``http://192.168.4.1:81/stream``; ``192.168.4.1:8080`` ->
    ``http://192.168.4.1:8080/stream``; full URLs with a path are returned unchanged.
    """
    src = source.strip()
    if "://" not in src:
        src = "http://" + src
    parts = urllib.parse.urlsplit(src)
    if parts.path not in ("", "/"):
        return src
    netloc = parts.netloc if parts.port else f"{parts.hostname}:{ESP32_STREAM_PORT}"
    return urllib.parse.urlunsplit((parts.scheme, netloc, ESP32_STREAM_PATH, parts.query, ""))


def esp32_snapshot_url(source: str) -> str:
    """Expand an ESP32 address into its JPEG snapshot URL (``http://<ip>/capture``)."""
    src = source.strip()
    if "://" not in src:
        src = "http://" + src
    parts = urllib.parse.urlsplit(src)
    if parts.path not in ("", "/"):
        return src
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, ESP32_SNAPSHOT_PATH, parts.query, ""))


class MjpegStreamParser:
    """Incremental parser that splits a multipart MJPEG byte stream into JPEG payloads.

    Uses each part's ``Content-Length`` header when present (exact, robust to stray markers)
    and falls back to JPEG SOI/EOI marker scanning for servers that omit it.
    """

    def __init__(self, max_buffer_bytes: int = 8 * 1024 * 1024) -> None:
        self._buf = bytearray()
        self._max_buffer = max_buffer_bytes

    def reset(self) -> None:
        self._buf.clear()

    def feed(self, data: bytes) -> list[bytes]:
        """Append bytes and return every complete JPEG found, oldest first."""
        self._buf += data
        frames: list[bytes] = []
        while True:
            soi = self._buf.find(_SOI)
            if soi < 0:
                # Keep a trailing 0xFF in case the SOI marker is split across chunks.
                if len(self._buf) > 1:
                    del self._buf[:-1]
                break

            header = bytes(self._buf[:soi])
            matches = _CONTENT_LENGTH_RE.findall(header)
            if matches:
                length = int(matches[-1])
                if length >= 4:
                    if len(self._buf) < soi + length:
                        break
                    frames.append(bytes(self._buf[soi : soi + length]))
                    del self._buf[: soi + length]
                    continue

            eoi = self._buf.find(_EOI, soi + 2)
            if eoi < 0:
                break
            frames.append(bytes(self._buf[soi : eoi + 2]))
            del self._buf[: eoi + 2]

        if len(self._buf) > self._max_buffer:
            # Corrupted / non-JPEG stream: drop everything rather than grow without bound.
            logger.warning("MJPEG buffer exceeded %d bytes without a frame; resetting", self._max_buffer)
            self._buf.clear()
        return frames


def decode_jpeg(data: bytes, *, monochrome: bool = False) -> np.ndarray | None:
    """Decode JPEG bytes to a BGR (or grayscale) image; None for corrupt payloads."""
    if not data:
        return None
    flag = cv2.IMREAD_GRAYSCALE if monochrome else cv2.IMREAD_COLOR
    return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), flag)


def _connect_hint(url: str) -> str:
    return (
        f" Could not reach {url}. Check the camera module is powered and on the same network, "
        "and that the URL opens in a browser. ESP32 CameraWebServer streams at "
        "http://<ip>:81/stream and serves snapshots at http://<ip>/capture. The ESP32 only "
        "serves ONE stream client at a time, so close any browser tab showing it."
    )


class _NetworkSourceBase(CameraSource):
    """Shared packet building, stats, and reconnect pacing for HTTP sources."""

    def __init__(self, config: CameraConfig, url: str) -> None:
        self._cfg = config
        self._url = url
        self._seq = 0
        self._frames = 0
        self._dropped = 0
        self._corrupt = 0
        self._reconnects = 0
        self._last_shape: tuple[int, ...] = ()
        self._next_attempt_mono = 0.0
        self._closed = False

    @property
    def url(self) -> str:
        return self._url

    def _wait_for_retry_slot(self) -> bool:
        """Sleep briefly until the next reconnect attempt is due; True when it is due now."""
        now = time.monotonic()
        if now < self._next_attempt_mono:
            time.sleep(min(0.05, self._next_attempt_mono - now))
            return False
        self._next_attempt_mono = now + max(0.1, float(self._cfg.reconnect_delay_s))
        return True

    def _make_packet(self, jpeg: bytes) -> FramePacket | None:
        raw = decode_jpeg(jpeg, monochrome=self._cfg.monochrome)
        if raw is None:
            self._corrupt += 1
            return None
        now_mono_ns = time.monotonic_ns()
        self._seq += 1
        self._frames += 1
        img, is_mono = apply_frame_transforms(
            raw,
            flip_horizontal=self._cfg.flip_horizontal,
            flip_vertical=self._cfg.flip_vertical,
            rotate_deg=self._cfg.rotate_deg,
            monochrome=self._cfg.monochrome,
        )
        self._last_shape = img.shape
        return FramePacket(
            seq=self._seq,
            captured_epoch_ms=int(time.time() * 1000),
            captured_mono_ns=now_mono_ns,
            image=img,
            is_monochrome=is_mono,
        )

    def actual_properties(self) -> dict[str, Any]:
        h = int(self._last_shape[0]) if self._last_shape else 0
        w = int(self._last_shape[1]) if len(self._last_shape) > 1 else 0
        return {
            "source": self._cfg.source,
            "url": self._url,
            "width": w,
            "height": h,
            "frames": self._frames,
            "stale_dropped": self._dropped,
            "corrupt": self._corrupt,
            "reconnects": self._reconnects,
        }


class MjpegHttpSource(_NetworkSourceBase):
    """Low-latency HTTP multipart MJPEG reader (ESP32-CAM, IP webcams, OctoPrint, etc.)."""

    def __init__(self, config: CameraConfig, url: str) -> None:
        super().__init__(config, url)
        self._resp: http.client.HTTPResponse | None = None
        self._parser = MjpegStreamParser()

    def _connect(self) -> None:
        req = urllib.request.Request(
            self._url,
            headers={"User-Agent": "eyetrack/0.1", "Accept": "multipart/x-mixed-replace,image/jpeg"},
        )
        resp = urllib.request.urlopen(req, timeout=float(self._cfg.network_timeout_s))
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if "multipart" not in ctype and "jpeg" not in ctype and "octet-stream" not in ctype:
            resp.close()
            raise ValueError(
                f"{self._url} returned Content-Type {ctype!r}, not an MJPEG stream. "
                "For ESP32 CameraWebServer use http://<ip>:81/stream."
            )
        self._parser.reset()
        self._resp = resp

    def _drop_connection(self, reason: BaseException | str) -> None:
        if self._resp is not None:
            try:
                self._resp.close()
            except _NETWORK_ERRORS:
                pass
            self._resp = None
        if not self._closed:
            logger.warning("Lost camera stream %s (%s); reconnecting", self._url, reason)

    def open(self) -> None:
        self._closed = False
        try:
            self._connect()
        except _NETWORK_ERRORS as exc:
            raise RuntimeError(f"{exc}.{_connect_hint(self._url)}") from exc

    def read(self) -> FramePacket | None:
        if self._closed:
            return None
        if self._resp is None:
            if not self._cfg.reconnect:
                raise RuntimeError(f"Camera stream {self._url} disconnected (reconnect disabled)")
            if not self._wait_for_retry_slot():
                return None
            try:
                self._connect()
                self._reconnects += 1
                logger.warning("Reconnected to camera stream %s", self._url)
            except _NETWORK_ERRORS as exc:
                logger.warning("Camera stream %s unavailable: %s", self._url, exc)
                return None

        resp = self._resp
        assert resp is not None
        try:
            frames: list[bytes] = []
            while not frames:
                chunk = resp.read1(65536)
                if not chunk:
                    raise ConnectionError("stream closed by camera")
                frames = self._parser.feed(chunk)
        except _NETWORK_ERRORS as exc:
            self._drop_connection(exc)
            return None

        # Only the newest frame matters for latency; count the rest as stale drops.
        self._dropped += len(frames) - 1
        return self._make_packet(frames[-1])

    def close(self) -> None:
        self._closed = True
        self._drop_connection("closed")


class HttpSnapshotSource(_NetworkSourceBase):
    """Polls a single-JPEG endpoint (ESP32 ``/capture``) at up to ``camera.fps``."""

    def __init__(self, config: CameraConfig, url: str) -> None:
        super().__init__(config, url)
        self._last_poll_ns = 0
        self._failing = False

    def _fetch(self) -> bytes:
        req = urllib.request.Request(self._url, headers={"User-Agent": "eyetrack/0.1"})
        with urllib.request.urlopen(req, timeout=float(self._cfg.network_timeout_s)) as resp:
            return resp.read()

    def open(self) -> None:
        self._closed = False
        try:
            data = self._fetch()
        except _NETWORK_ERRORS as exc:
            raise RuntimeError(f"{exc}.{_connect_hint(self._url)}") from exc
        if decode_jpeg(data) is None:
            raise RuntimeError(f"{self._url} did not return a JPEG image")

    def read(self) -> FramePacket | None:
        if self._closed:
            return None
        if self._failing and not self._wait_for_retry_slot():
            return None
        if self._cfg.fps > 0 and self._last_poll_ns:
            period_ns = int(1e9 / self._cfg.fps)
            wait_ns = period_ns - (time.monotonic_ns() - self._last_poll_ns)
            if wait_ns > 0:
                time.sleep(wait_ns / 1e9)
        self._last_poll_ns = time.monotonic_ns()
        try:
            data = self._fetch()
        except _NETWORK_ERRORS as exc:
            if not self._cfg.reconnect:
                raise RuntimeError(f"Snapshot request to {self._url} failed: {exc}") from exc
            if not self._failing:
                logger.warning("Snapshot request to %s failed (%s); retrying", self._url, exc)
            self._failing = True
            return None
        if self._failing:
            self._failing = False
            self._reconnects += 1
            logger.warning("Camera snapshots from %s recovered", self._url)
        return self._make_packet(data)

    def close(self) -> None:
        self._closed = True
