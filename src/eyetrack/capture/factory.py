"""Select and build the right CameraSource for a config on any OS.

``camera.backend = "auto"`` infers the source type from ``camera.source``:

==========================================  ==================
source                                      resolved backend
==========================================  ==================
``0``, ``1``, ``/dev/video0``               ``native`` webcam (V4L2 / AVFoundation / DSHOW+MSMF)
``192.168.4.1``, ``esp32cam.local``         ``esp32`` (-> http://<ip>:81/stream)
``http://<ip>:81/stream`` (any HTTP URL)    ``mjpeg``
``http://<ip>/capture``, ``*.jpg``          ``http_snapshot``
``rtsp://...``, ``udp://...``               ``url`` (OpenCV FFMPEG)
``synthetic``                               ``synthetic``
existing file path                          ``video``
==========================================  ==================
"""

from __future__ import annotations

from pathlib import Path
import urllib.parse

from eyetrack.capture.base import CameraSource
from eyetrack.capture.network import (
    HttpSnapshotSource,
    MjpegHttpSource,
    esp32_snapshot_url,
    esp32_stream_url,
    is_bare_host,
)
from eyetrack.capture.synthetic import SyntheticEyeSource
from eyetrack.capture.video_file import VideoFileSource
from eyetrack.capture.webcam import LocalCameraSource
from eyetrack.config import CameraConfig, TrackerConfig

LOCAL_CAMERA_BACKENDS = ("native", "v4l2", "avfoundation", "dshow", "msmf", "any")
_SNAPSHOT_SUFFIXES = ("/capture", "/snapshot", "/jpg", ".jpg", ".jpeg")
_OPENCV_URL_SCHEMES = ("rtsp://", "rtsps://", "rtmp://", "udp://", "tcp://", "rtp://")


def resolve_backend(camera: CameraConfig) -> str:
    """Return the concrete backend for ``camera``, inferring it when backend is ``auto``."""
    if camera.backend != "auto":
        return camera.backend

    src = camera.source
    text = str(src).strip()
    low = text.lower()
    if isinstance(src, int) or text.lstrip("-").isdigit():
        return "native"
    if low == "synthetic":
        return "synthetic"
    if low.startswith(("http://", "https://")):
        path = urllib.parse.urlsplit(text).path.lower().rstrip("/")
        return "http_snapshot" if path.endswith(_SNAPSHOT_SUFFIXES) else "mjpeg"
    if low.startswith(_OPENCV_URL_SCHEMES):
        return "url"
    if low.startswith("/dev/"):
        return "native"
    if Path(text).exists():
        return "video"
    if is_bare_host(text):
        return "esp32"
    raise ValueError(
        f"Cannot infer camera backend for source {src!r}. Use a camera index (0), an ESP32 "
        "address (192.168.4.1), a stream URL (http://..., rtsp://...), a video file path, "
        "or 'synthetic'; or set camera.backend explicitly."
    )


def build_camera_source(cfg: TrackerConfig) -> CameraSource:
    """Create the appropriate CameraSource from TrackerConfig."""
    cam = cfg.camera
    backend = resolve_backend(cam)

    if backend == "synthetic":
        return SyntheticEyeSource(
            width=cam.width,
            height=cam.height,
            fps=cam.fps if cam.fps > 0 else 60.0,
            monochrome=cam.monochrome,
            pace=True,
        )
    if backend == "video":
        return VideoFileSource(cam, loop=False, pace_to_fps=True)
    if backend == "esp32":
        return MjpegHttpSource(cam, esp32_stream_url(str(cam.source)))
    if backend == "mjpeg":
        return MjpegHttpSource(cam, str(cam.source).strip())
    if backend == "http_snapshot":
        src = str(cam.source).strip()
        url = esp32_snapshot_url(src) if is_bare_host(src) else src
        return HttpSnapshotSource(cam, url)
    if backend == "url":
        return LocalCameraSource(cam, backend="url")
    if backend in LOCAL_CAMERA_BACKENDS:
        return LocalCameraSource(cam, backend=backend)
    raise ValueError(f"Unknown camera backend {backend!r}")
