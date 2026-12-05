"""Command-line interface for running, benchmarking, and calibrating eyetrack."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
import time

import cv2

from eyetrack.config import CAMERA_BACKENDS, TrackerConfig, load_config, validate_config
from eyetrack.pipeline.engine import EyeTrackingEngine
from eyetrack.ui.calibration_ui import run_interactive_calibration
from eyetrack.ui.overlay import draw_tracking_overlay


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eyetrack",
        description="Lightweight real-time modular eye-tracking system.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "-c",
            "--config",
            type=str,
            default="configs/default_webcam.toml",
            help="Path to .toml, .json, or .yaml config file",
        )
        p.add_argument(
            "--source",
            type=str,
            default=None,
            help=(
                "Override camera source: webcam index (0), ESP32 address (192.168.4.1), "
                "stream URL (http://ip:81/stream, rtsp://...), video file, or 'synthetic'"
            ),
        )
        p.add_argument(
            "--backend",
            choices=list(CAMERA_BACKENDS),
            default=None,
            help="Override camera backend (default with --source: auto-detect)",
        )
        p.add_argument("--cam-width", type=int, default=None, help="Override capture width")
        p.add_argument("--cam-height", type=int, default=None, help="Override capture height")
        p.add_argument("--cam-fps", type=float, default=None, help="Override camera requested FPS")
        p.add_argument("--acq-fps", type=float, default=None, help="Override acquisition publication FPS (0=unthrottled)")
        p.add_argument("--proc-width", type=int, default=None, help="Override processing width")
        p.add_argument("--proc-height", type=int, default=None, help="Override processing height")
        p.add_argument("--proc-fps", type=float, default=None, help="Override processing target FPS (0=event-driven)")
        p.add_argument("--mode", choices=["binocular_mediapipe", "wearable_monocular"], default=None)

    p_run = sub.add_parser("run", help="Run real-time eye tracking")
    _add_common(p_run)
    p_run.add_argument("--preview", action="store_true", help="Show OpenCV diagnostic preview window")
    p_run.add_argument("--no-preview", action="store_true", help="Disable OpenCV preview window")
    p_run.add_argument("--stdout", action="store_true", help="Emit GazePacket JSONL to stdout")
    p_run.add_argument("--jsonl", type=str, default=None, help="Write GazePacket JSONL to file")
    p_run.add_argument("--udp", type=str, default=None, help="Stream GazePacket UDP to host:port")
    p_run.add_argument("--calibration", type=str, default=None, help="Path to CalibrationProfile JSON")
    p_run.add_argument("--frames", type=int, default=0, help="Stop after N processed frames (0=continuous)")

    p_bench = sub.add_parser("benchmark", help="Benchmark throughput, latency, and RSS memory")
    _add_common(p_bench)
    p_bench.add_argument("--frames", type=int, default=120, help="Number of frames to benchmark")

    p_cal = sub.add_parser("calibrate", help="Run 5/9-point screen calibration")
    _add_common(p_cal)
    p_cal.add_argument("--points", type=int, choices=[5, 9], default=9)
    p_cal.add_argument("--screen-width", type=int, default=1280)
    p_cal.add_argument("--screen-height", type=int, default=720)
    p_cal.add_argument("--user-id", type=str, default="user_01")
    p_cal.add_argument("--model", choices=["poly1", "poly2"], default="poly2")
    p_cal.add_argument("--out", type=str, default="profiles/user_01.json")
    p_cal.add_argument("--fullscreen", action="store_true")

    return parser


def _apply_overrides(cfg: TrackerConfig, args: argparse.Namespace) -> TrackerConfig:
    if args.source is not None:
        cfg.camera.source = int(args.source) if args.source.isdigit() else args.source
        # A new source on the command line is auto-detected unless --backend says otherwise
        cfg.camera.backend = "auto"
    if args.backend is not None:
        cfg.camera.backend = args.backend
    if args.cam_width is not None:
        cfg.camera.width = args.cam_width
    if args.cam_height is not None:
        cfg.camera.height = args.cam_height
    if args.cam_fps is not None:
        cfg.camera.fps = args.cam_fps
    if args.acq_fps is not None:
        cfg.camera.acquisition_fps = args.acq_fps
    if args.proc_width is not None:
        cfg.processing.width = args.proc_width
    if args.proc_height is not None:
        cfg.processing.height = args.proc_height
    if args.proc_fps is not None:
        cfg.processing.target_fps = args.proc_fps
    if args.mode is not None:
        cfg.processing.mode = args.mode
    return cfg


def _cmd_run(cfg: TrackerConfig, args: argparse.Namespace) -> int:
    if args.preview:
        cfg.display.show_preview = True
    if args.no_preview:
        cfg.display.show_preview = False
    if args.stdout:
        cfg.transport.stdout_jsonl = True
    if args.jsonl is not None:
        cfg.transport.jsonl_path = args.jsonl
    if args.udp is not None:
        host, _, port_str = args.udp.partition(":")
        cfg.transport.udp_host = host or "127.0.0.1"
        cfg.transport.udp_port = int(port_str) if port_str else 5555
    if args.calibration is not None:
        cfg.gaze.calibration_profile_path = args.calibration

    with EyeTrackingEngine(cfg) as engine:
        try:
            for frame_pkt, result in engine.iter_results(max_frames=args.frames):
                if cfg.display.show_preview:
                    vis = draw_tracking_overlay(frame_pkt.image, result, cfg.display)
                    cv2.imshow(cfg.display.window_name, vis)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q") or key == 27:
                        break
                    if key == ord("r"):
                        engine.recenter_neutral()
        except KeyboardInterrupt:
            pass
        finally:
            if cfg.display.show_preview:
                cv2.destroyAllWindows()

        summary = engine.metrics.summary(
            capture_fps=result.capture_fps if "result" in locals() else 0.0,
        )
        print(json.dumps(summary, indent=2), file=sys.stderr)
    return 0


def _cmd_benchmark(cfg: TrackerConfig, args: argparse.Namespace) -> int:
    cfg.display.show_preview = False
    cfg.transport.stdout_jsonl = False
    t0 = time.monotonic()
    last_cap_fps = 0.0
    with EyeTrackingEngine(cfg) as engine:
        for _, res in engine.iter_results(max_frames=args.frames):
            last_cap_fps = res.capture_fps
        summary = engine.metrics.summary(capture_fps=last_cap_fps)
        summary["wall_seconds"] = round(time.monotonic() - t0, 3)
        print(json.dumps(summary, indent=2))
    return 0


def _cmd_calibrate(cfg: TrackerConfig, args: argparse.Namespace) -> int:
    with EyeTrackingEngine(cfg) as engine:
        cal = run_interactive_calibration(
            engine,
            points=args.points,
            screen_width=args.screen_width,
            screen_height=args.screen_height,
            user_id=args.user_id,
            model_type=args.model,
            output_path=args.out,
            fullscreen=args.fullscreen,
        )
        print(
            f"Calibration saved to {args.out} (model={cal.profile.model}, "
            f"fit_error_px={cal.profile.fit_error_px:.2f})"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[eyetrack] %(levelname)s %(message)s")
    parser = _build_parser()
    args = parser.parse_args(argv)
    cfg_path = Path(args.config)
    cfg = load_config(cfg_path) if cfg_path.exists() else TrackerConfig()
    cfg = _apply_overrides(cfg, args)
    validate_config(cfg)

    if args.command == "run":
        return _cmd_run(cfg, args)
    if args.command == "benchmark":
        return _cmd_benchmark(cfg, args)
    if args.command == "calibrate":
        return _cmd_calibrate(cfg, args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
