"""Local HTTP server that imitates an ESP32-CAM so the pipeline can be tested without hardware.

Serves ``/stream`` (multipart MJPEG, same framing as the ESP32 CameraWebServer example) and
``/capture`` (single JPEG). Frames come from a webcam, a video file, or the synthetic source.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
import time
from typing import Callable

import cv2
import numpy as np

BOUNDARY = "123456789000000000000987654321"

FrameProvider = Callable[[], "np.ndarray | None"]


def synthetic_frame_provider(width: int = 640, height: int = 480) -> FrameProvider:
    """Moving bright square on a gradient: cheap frames that still change every call."""
    base = np.tile(np.linspace(30, 200, width, dtype=np.uint8), (height, 1))
    state = {"i": 0}

    def _next() -> np.ndarray:
        img = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
        x = (state["i"] * 7) % max(1, width - 40)
        cv2.rectangle(img, (x, height // 2 - 20), (x + 40, height // 2 + 20), (255, 255, 255), -1)
        cv2.putText(img, f"fake esp32 #{state['i']}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        state["i"] += 1
        return img

    return _next


class FakeEsp32CamServer:
    """Threaded MJPEG/JPEG HTTP server; use as a context manager in tests."""

    def __init__(
        self,
        frame_provider: FrameProvider | None = None,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        fps: float = 20.0,
        jpeg_quality: int = 80,
        send_content_length: bool = True,
        max_frames_per_client: int = 0,
    ) -> None:
        self.frame_provider = frame_provider or synthetic_frame_provider()
        self.fps = fps
        self.jpeg_quality = jpeg_quality
        self.send_content_length = send_content_length
        self.max_frames_per_client = max_frames_per_client
        self.stream_clients = 0
        self._lock = threading.Lock()
        server = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args) -> None:  # silence default stderr logging
                return

            def do_GET(self) -> None:  # noqa: N802 - http.server API
                if self.path.startswith("/stream"):
                    server._serve_stream(self)
                elif self.path.startswith("/capture"):
                    server._serve_capture(self)
                else:
                    body = b"<html><body>Fake ESP32-CAM: /stream on this port, /capture</body></html>"
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

        self._httpd = ThreadingHTTPServer((host, port), Handler)
        self._httpd.daemon_threads = True
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        return int(self._httpd.server_address[1])

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def _encode(self) -> bytes | None:
        with self._lock:
            img = self.frame_provider()
        if img is None:
            return None
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        return buf.tobytes() if ok else None

    def _serve_capture(self, h: BaseHTTPRequestHandler) -> None:
        jpg = self._encode()
        if jpg is None:
            h.send_error(503)
            return
        h.send_response(200)
        h.send_header("Content-Type", "image/jpeg")
        h.send_header("Content-Length", str(len(jpg)))
        h.end_headers()
        h.wfile.write(jpg)

    def _serve_stream(self, h: BaseHTTPRequestHandler) -> None:
        self.stream_clients += 1
        h.close_connection = True
        h.send_response(200)
        h.send_header("Content-Type", f"multipart/x-mixed-replace;boundary={BOUNDARY}")
        h.send_header("Access-Control-Allow-Origin", "*")
        h.end_headers()
        period = 1.0 / self.fps if self.fps > 0 else 0.0
        sent = 0
        try:
            while self.max_frames_per_client <= 0 or sent < self.max_frames_per_client:
                t0 = time.monotonic()
                jpg = self._encode()
                if jpg is None:
                    break
                head = f"\r\n--{BOUNDARY}\r\nContent-Type: image/jpeg\r\n"
                if self.send_content_length:
                    head += f"Content-Length: {len(jpg)}\r\n"
                head += f"X-Timestamp: {time.time():.6f}\r\n\r\n"
                h.wfile.write(head.encode("ascii") + jpg)
                h.wfile.flush()
                sent += 1
                if period:
                    time.sleep(max(0.0, period - (time.monotonic() - t0)))
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def start(self) -> "FakeEsp32CamServer":
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="fake-esp32", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def __enter__(self) -> "FakeEsp32CamServer":
        return self.start()

    def __exit__(self, *_exc) -> None:
        self.stop()
