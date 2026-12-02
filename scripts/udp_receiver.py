"""Minimal host-side UDP GazePacket receiver validating P-1 §6.1 schema."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import socket
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from eyetrack.contracts import GazePacket  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Listen for UDP GazePacket JSON datagrams.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5555)
    args = parser.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((args.host, args.port))
    print(f"Listening for GazePackets on udp://{args.host}:{args.port} ...")
    try:
        while True:
            data, _ = sock.recvfrom(4096)
            for line in data.decode("utf-8").splitlines():
                if not line.strip():
                    continue
                pkt = GazePacket.from_dict(json.loads(line))
                print(
                    f"seq={pkt.seq:5d} theta=({pkt.theta_x:+6.2f}, {pkt.theta_y:+6.2f}) "
                    f"pupil=({pkt.pupil_px[0]:6.1f}, {pkt.pupil_px[1]:6.1f}) "
                    f"conf={pkt.confidence:.2f} open={pkt.eye_open} event={pkt.event}"
                )
    except KeyboardInterrupt:
        return 0
    finally:
        sock.close()


if __name__ == "__main__":
    raise SystemExit(main())
