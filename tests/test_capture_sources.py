"""Tests for cross-platform backend selection and ESP32 / MJPEG network camera sources."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from eyetrack.capture.base import AsyncCaptureRunner  # noqa: E402
from eyetrack.capture.factory import build_camera_source, resolve_backend  # noqa: E402
from eyetrack.capture.fake_esp32 import FakeEsp32CamServer  # noqa: E402
from eyetrack.capture.network import (  # noqa: E402
    HttpSnapshotSource,
    MjpegHttpSource,
    MjpegStreamParser,
    esp32_snapshot_url,
    esp32_stream_url,
)
from eyetrack.capture.webcam import LocalCameraSource, capture_api_candidates  # noqa: E402
from eyetrack.config import CameraConfig, TrackerConfig, config_from_dict  # noqa: E402
from eyetrack.pipeline.engine import EyeTrackingEngine  # noqa: E402


def _jpeg(value: int, size: tuple[int, int] = (32, 24)) -> bytes:
    img = np.full((size[1], size[0], 3), value, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _part(jpg: bytes, with_length: bool = True) -> bytes:
    head = b"\r\n--123456789000000000000987654321\r\nContent-Type: image/jpeg\r\n"
    if with_length:
        head += b"Content-Length: " + str(len(jpg)).encode() + b"\r\n"
    return head + b"X-Timestamp: 1.0\r\n\r\n" + jpg


def _cam(**kw) -> CameraConfig:
    cam = CameraConfig()
    for k, v in kw.items():
        setattr(cam, k, v)
    return cam


class TestBackendResolution(unittest.TestCase):
    def test_auto_inference(self) -> None:
        cases = {
            0: "native",
            "1": "native",
            "/dev/video0": "native",
            "synthetic": "synthetic",
            "192.168.4.1": "esp32",
            "192.168.4.1:81": "esp32",
            "esp32cam.local": "esp32",
            "http://192.168.4.1:81/stream": "mjpeg",
            "http://192.168.4.1/capture": "http_snapshot",
            "https://cam.example/snap.jpg": "http_snapshot",
            "rtsp://10.0.0.5:554/live": "url",
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertEqual(resolve_backend(_cam(source=source, backend="auto")), expected)

    def test_auto_video_file_and_unknown(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".mp4") as fh:
            self.assertEqual(resolve_backend(_cam(source=fh.name, backend="auto")), "video")
        with self.assertRaises(ValueError):
            resolve_backend(_cam(source="definitely not a camera", backend="auto"))

    def test_explicit_backend_is_kept(self) -> None:
        self.assertEqual(resolve_backend(_cam(source=0, backend="dshow")), "dshow")

    def test_native_api_order_per_os(self) -> None:
        def names(backend: str, plat: str) -> list[str]:
            return [n for n, _ in capture_api_candidates(backend, plat)]

        self.assertEqual(names("native", "linux"), ["v4l2", "any"])
        self.assertEqual(names("native", "darwin"), ["avfoundation", "any"])
        self.assertEqual(names("native", "win32"), ["dshow", "msmf", "any"])
        # Linux-oriented "v4l2" configs keep working on other OSes
        self.assertEqual(names("v4l2", "darwin"), ["avfoundation", "any"])
        self.assertEqual(names("v4l2", "win32"), ["dshow", "msmf", "any"])
        self.assertEqual(names("v4l2", "linux"), ["v4l2"])

    def test_esp32_url_expansion(self) -> None:
        self.assertEqual(esp32_stream_url("192.168.4.1"), "http://192.168.4.1:81/stream")
        self.assertEqual(esp32_stream_url("192.168.4.1:8080"), "http://192.168.4.1:8080/stream")
        self.assertEqual(esp32_stream_url("http://cam.local/"), "http://cam.local:81/stream")
        self.assertEqual(esp32_stream_url("http://1.2.3.4:81/mjpeg/1"), "http://1.2.3.4:81/mjpeg/1")
        self.assertEqual(esp32_snapshot_url("192.168.4.1"), "http://192.168.4.1/capture")

    def test_factory_builds_expected_types(self) -> None:
        cfg = TrackerConfig()
        cfg.camera.source = "192.168.4.1"
        self.assertIsInstance(build_camera_source(cfg), MjpegHttpSource)
        cfg.camera.source = "http://192.168.4.1/capture"
        self.assertIsInstance(build_camera_source(cfg), HttpSnapshotSource)
        cfg.camera.source = 0
        self.assertIsInstance(build_camera_source(cfg), LocalCameraSource)

    def test_config_rejects_unknown_backend(self) -> None:
        with self.assertRaises(ValueError):
            config_from_dict({"camera": {"backend": "webcam9000"}})
        cfg = config_from_dict({"camera": {"backend": "esp32", "source": "10.0.0.7"}})
        self.assertEqual(cfg.camera.backend, "esp32")


class TestMjpegStreamParser(unittest.TestCase):
    def test_content_length_frames_split_across_chunks(self) -> None:
        jpgs = [_jpeg(v) for v in (10, 120, 240)]
        stream = b"".join(_part(j) for j in jpgs)
        parser = MjpegStreamParser()
        out: list[bytes] = []
        for i in range(0, len(stream), 7):  # tiny chunks split headers and markers
            out.extend(parser.feed(stream[i : i + 7]))
        self.assertEqual(out, jpgs)

    def test_marker_fallback_without_content_length(self) -> None:
        jpgs = [_jpeg(v) for v in (50, 200)]
        stream = b"".join(_part(j, with_length=False) for j in jpgs)
        parser = MjpegStreamParser()
        out = parser.feed(stream[:100]) + parser.feed(stream[100:])
        self.assertEqual(out, jpgs)

    def test_garbage_is_bounded(self) -> None:
        parser = MjpegStreamParser(max_buffer_bytes=1024)
        self.assertEqual(parser.feed(b"\xff\xd8" + b"x" * 5000), [])
        jpg = _jpeg(90)
        self.assertEqual(parser.feed(_part(jpg)), [jpg])


class TestNetworkSources(unittest.TestCase):
    def _read_frames(self, source, n: int, timeout_s: float = 5.0) -> list:
        frames = []
        deadline = time.monotonic() + timeout_s
        while len(frames) < n and time.monotonic() < deadline:
            pkt = source.read()
            if pkt is not None:
                frames.append(pkt)
        return frames

    def test_mjpeg_stream_from_fake_esp32(self) -> None:
        with FakeEsp32CamServer(fps=60.0) as server:
            cam = _cam(source=f"{server.base_url}/stream", backend="auto")
            src = build_camera_source(TrackerConfig(camera=cam))
            src.open()
            try:
                frames = self._read_frames(src, 5)
            finally:
                src.close()
        self.assertEqual(len(frames), 5)
        self.assertEqual(frames[0].image.shape, (480, 640, 3))
        self.assertEqual([f.seq for f in frames], [1, 2, 3, 4, 5])

    def test_esp32_backend_with_host_and_port(self) -> None:
        with FakeEsp32CamServer(fps=60.0, send_content_length=False) as server:
            cam = _cam(source=f"127.0.0.1:{server.port}", backend="esp32", monochrome=True)
            src = build_camera_source(TrackerConfig(camera=cam))
            self.assertEqual(src.url, f"http://127.0.0.1:{server.port}/stream")
            src.open()
            try:
                frames = self._read_frames(src, 3)
            finally:
                src.close()
        self.assertEqual(len(frames), 3)
        self.assertTrue(frames[0].is_monochrome)
        self.assertEqual(frames[0].image.ndim, 2)

    def test_snapshot_source(self) -> None:
        with FakeEsp32CamServer() as server:
            cam = _cam(source=f"{server.base_url}/capture", backend="auto", fps=100.0)
            src = build_camera_source(TrackerConfig(camera=cam))
            src.open()
            try:
                frames = self._read_frames(src, 3)
            finally:
                src.close()
        self.assertEqual(len(frames), 3)

    def test_reconnects_after_stream_drops(self) -> None:
        # Server ends each stream after 3 frames, like an ESP32 rebooting or WiFi dropping
        with FakeEsp32CamServer(fps=60.0, max_frames_per_client=3) as server:
            cam = _cam(source=f"{server.base_url}/stream", backend="mjpeg", reconnect_delay_s=0.1)
            src = build_camera_source(TrackerConfig(camera=cam))
            src.open()
            try:
                frames = self._read_frames(src, 7, timeout_s=8.0)
                props = src.actual_properties()
            finally:
                src.close()
        self.assertEqual(len(frames), 7)
        self.assertGreaterEqual(props["reconnects"], 2)
        self.assertGreaterEqual(server.stream_clients, 3)

    def test_unreachable_camera_gives_helpful_error(self) -> None:
        cam = _cam(source="http://127.0.0.1:9/stream", backend="mjpeg", network_timeout_s=1.0)
        src = build_camera_source(TrackerConfig(camera=cam))
        with self.assertRaises(RuntimeError) as ctx:
            src.open()
        self.assertIn(":81/stream", str(ctx.exception))

    def test_html_page_is_rejected(self) -> None:
        with FakeEsp32CamServer() as server:
            cam = _cam(source=f"{server.base_url}/", backend="mjpeg")
            with self.assertRaises(RuntimeError):
                build_camera_source(TrackerConfig(camera=cam)).open()

    def test_async_runner_and_engine_over_esp32_stream(self) -> None:
        with FakeEsp32CamServer(fps=60.0) as server:
            cfg = TrackerConfig()
            cfg.camera.source = f"127.0.0.1:{server.port}"
            cfg.camera.backend = "esp32"
            cfg.camera.monochrome = True
            cfg.processing.mode = "wearable_monocular"
            cfg.gaze.head_pose_compensation = False

            runner = AsyncCaptureRunner(build_camera_source(cfg))
            runner.start()
            try:
                pkt = runner.slot.wait_next(0, timeout_s=3.0)
            finally:
                runner.stop()
            self.assertIsNotNone(pkt)

            with EyeTrackingEngine(cfg) as engine:
                results = list(engine.iter_results(max_frames=5))
        self.assertEqual(len(results), 5)


if __name__ == "__main__":
    unittest.main()
