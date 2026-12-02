"""Low-latency UDP and non-blocking TCP socket sinks for GazePacket streaming (P-1 §6.2)."""

from __future__ import annotations

import socket
import threading

from eyetrack.contracts import GazePacket
from eyetrack.transport.base import GazeSink


class UdpGazeSink(GazeSink):
    """Fire-and-forget UDP JSON datagram emitter for minimal latency."""

    def __init__(self, host: str = "127.0.0.1", port: int = 5555) -> None:
        self._host = host
        self._port = int(port)
        self._sock: socket.socket | None = None

    def open(self) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setblocking(False)

    def publish(self, packet: GazePacket) -> None:
        if self._sock is None:
            return
        payload = (packet.to_json() + "\n").encode("utf-8")
        try:
            self._sock.sendto(payload, (self._host, self._port))
        except BlockingIOError:
            pass

    def close(self) -> None:
        if self._sock is not None:
            self._sock.close()
            self._sock = None


class TcpGazeServerSink(GazeSink):
    """Non-blocking TCP broadcast server allowing desktop apps to connect/reconnect anytime."""

    def __init__(self, host: str = "127.0.0.1", port: int = 5556) -> None:
        self._host = host
        self._port = int(port)
        self._server: socket.socket | None = None
        self._clients: list[socket.socket] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._accept_thread: threading.Thread | None = None

    def open(self) -> None:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self._host, self._port))
        srv.listen(4)
        srv.settimeout(0.25)
        self._server = srv
        self._stop.clear()
        self._accept_thread = threading.Thread(
            target=self._accept_loop, name="eyetrack-tcp-accept", daemon=True
        )
        self._accept_thread.start()

    def _accept_loop(self) -> None:
        assert self._server is not None
        while not self._stop.is_set():
            try:
                conn, _ = self._server.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.setblocking(False)
            with self._lock:
                self._clients.append(conn)

    def publish(self, packet: GazePacket) -> None:
        payload = (packet.to_json() + "\n").encode("utf-8")
        dead: list[socket.socket] = []
        with self._lock:
            for conn in self._clients:
                try:
                    conn.sendall(payload)
                except BlockingIOError:
                    continue
                except OSError:
                    dead.append(conn)
            for conn in dead:
                self._clients.remove(conn)
                try:
                    conn.close()
                except OSError:
                    pass

    def close(self) -> None:
        self._stop.set()
        if self._server is not None:
            try:
                self._server.close()
            except OSError:
                pass
            self._server = None
        if self._accept_thread is not None:
            self._accept_thread.join(timeout=1.0)
            self._accept_thread = None
        with self._lock:
            for conn in self._clients:
                try:
                    conn.close()
                except OSError:
                    pass
            self._clients.clear()
