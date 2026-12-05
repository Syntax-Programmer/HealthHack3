"""Benchmark camera acquisition throughput and per-stage CV latency budget."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from eyetrack.capture.base import AsyncCaptureRunner  # noqa: E402
from eyetrack.config import TrackerConfig, load_config  # noqa: E402
from eyetrack.pipeline.engine import EyeTrackingEngine, build_camera_source  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark camera acquisition and full CV pipeline.")
    parser.add_argument("-c", "--config", default="configs/default_webcam.toml")
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--capture-only", action="store_true", help="Measure raw camera FPS without CV")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic camera source")
    parser.add_argument(
        "--source",
        default=None,
        help="Camera source override: index, ESP32 address, stream URL, or video file (auto-detected)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config) if Path(args.config).exists() else TrackerConfig()
    if args.source is not None:
        cfg.camera.source = int(args.source) if args.source.isdigit() else args.source
        cfg.camera.backend = "auto"
    if args.synthetic:
        cfg.camera.backend = "synthetic"
        cfg.camera.source = "synthetic"
        cfg.processing.mode = "wearable_monocular"
        cfg.camera.monochrome = True

    if args.capture_only:
        src = build_camera_source(cfg)
        runner = AsyncCaptureRunner(src, acquisition_fps=cfg.camera.acquisition_fps)
        runner.start()
        t0 = time.monotonic()
        seq = 0
        count = 0
        try:
            while count < args.frames:
                pkt = runner.slot.wait_next(seq, timeout_s=2.0)
                if pkt is None:
                    break
                seq = pkt.seq
                count += 1
        finally:
            props = src.actual_properties()
            runner.stop()
        dt = max(time.monotonic() - t0, 1e-6)
        pub, drop = runner.slot.stats
        print(
            json.dumps(
                {
                    "mode": "capture_only",
                    "frames_read": count,
                    "published": pub,
                    "dropped": drop,
                    "wall_seconds": round(dt, 3),
                    "measured_fps": round(count / dt, 2),
                    "negotiated_camera": props,
                },
                indent=2,
            )
        )
        return 0

    cfg.display.show_preview = False
    cfg.transport.stdout_jsonl = False
    t0 = time.monotonic()
    last_cap = 0.0
    with EyeTrackingEngine(cfg) as engine:
        for _, res in engine.iter_results(max_frames=args.frames):
            last_cap = res.capture_fps
        summary = engine.metrics.summary(capture_fps=last_cap)
        summary["wall_seconds"] = round(time.monotonic() - t0, 3)
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
