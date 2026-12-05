"""Run a local fake ESP32-CAM (MJPEG /stream + JPEG /capture) for testing without hardware.

Examples:
    python scripts/fake_esp32_cam.py                       # synthetic frames on :8081
    python scripts/fake_esp32_cam.py --webcam 0            # re-stream your laptop webcam
    python scripts/fake_esp32_cam.py --video clip.mp4      # stream a recorded video

Then, in another terminal:
    python scripts/run_tracker.py --source http://127.0.0.1:8081/stream --preview
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import cv2  # noqa: E402

from eyetrack.capture.fake_esp32 import FakeEsp32CamServer, synthetic_frame_provider  # noqa: E402
from eyetrack.capture.webcam import native_api_order, capture_api_candidates  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (0.0.0.0 to expose on LAN)")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--fps", type=float, default=20.0)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--webcam", type=int, default=None, help="Re-stream local webcam index")
    group.add_argument("--video", type=str, default=None, help="Stream frames from a video file (loops)")
    args = parser.parse_args()

    provider = synthetic_frame_provider()
    cap = None
    if args.webcam is not None:
        for _name, api in capture_api_candidates("native"):
            cap = cv2.VideoCapture(args.webcam, api)
            if cap.isOpened():
                break
        if cap is None or not cap.isOpened():
            print(f"Could not open webcam {args.webcam} (tried {native_api_order()})", file=sys.stderr)
            return 1
    elif args.video is not None:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            print(f"Could not open video {args.video}", file=sys.stderr)
            return 1

    if cap is not None:
        def provider():  # type: ignore[no-redef]
            ok, frame = cap.read()
            if not ok and args.video is not None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()
            return frame if ok else None

    server = FakeEsp32CamServer(provider, host=args.host, port=args.port, fps=args.fps)
    server.start()
    shown_host = "127.0.0.1" if args.host in ("0.0.0.0", "") else args.host
    print(f"Fake ESP32-CAM running: http://{shown_host}:{server.port}/stream  (snapshot: /capture)", flush=True)
    print("Ctrl+C to stop.")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
        if cap is not None:
            cap.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
