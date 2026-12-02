"""Tests for UDP and non-blocking TCP GazePacket transports."""

from __future__ import annotations

import json
from pathlib import Path
import socket
import sys
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eyetrack.contracts import GazePacket  # noqa: E402
from eyetrack.transport.socket_sink import TcpGazeServerSink, UdpGazeSink  # noqa: E402


class TestTransport(unittest.TestCase):
    def test_udp_sink_delivers_valid_gaze_packet(self) -> None:
        rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        rx.bind(("127.0.0.1", 0))
        rx.settimeout(1.0)
        port = rx.getsockname()[1]

        sink = UdpGazeSink("127.0.0.1", port)
        sink.open()
        try:
            pkt = GazePacket(
                ts=1733040000999,
                seq=7,
                theta_x=3.5,
                theta_y=-1.2,
                pupil_px=(300.0, 220.0),
                confidence=0.91,
                eye_open=True,
                event="blink",
            )
            sink.publish(pkt)
            data, _ = rx.recvfrom(2048)
            decoded = GazePacket.from_dict(json.loads(data.decode("utf-8").strip()))
            self.assertEqual(decoded.seq, 7)
            self.assertEqual(decoded.event, "blink")
            self.assertAlmostEqual(decoded.theta_x, 3.5, places=3)
        finally:
            sink.close()
            rx.close()

    def test_tcp_server_sink_streams_to_connected_client(self) -> None:
        # Find ephemeral free port first
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.close()

        srv = TcpGazeServerSink("127.0.0.1", port)
        srv.open()
        client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        client.settimeout(1.5)
        try:
            client.connect(("127.0.0.1", port))
            time.sleep(0.05)
            pkt = GazePacket(
                ts=1733040001000,
                seq=11,
                theta_x=-2.1,
                theta_y=4.4,
                pupil_px=(120.0, 90.0),
                confidence=0.88,
                eye_open=True,
                event="none",
            )
            srv.publish(pkt)
            line = client.recv(2048).decode("utf-8").strip()
            decoded = GazePacket.from_dict(json.loads(line))
            self.assertEqual(decoded.seq, 11)
            self.assertAlmostEqual(decoded.theta_y, 4.4, places=3)
        finally:
            client.close()
            srv.close()


if __name__ == "__main__":
    unittest.main()
