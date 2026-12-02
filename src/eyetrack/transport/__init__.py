"""GazePacket transport sinks (JSONL, UDP, TCP, USB-Serial)."""

from __future__ import annotations

from eyetrack.config import TransportConfig
from eyetrack.transport.base import CompositeGazeSink, GazeSink
from eyetrack.transport.jsonl_sink import FileJsonlSink, StdoutJsonlSink
from eyetrack.transport.serial_sink import SerialGazeSink
from eyetrack.transport.socket_sink import TcpGazeServerSink, UdpGazeSink


def build_sinks(cfg: TransportConfig) -> CompositeGazeSink:
    """Construct configured GazeSink instances from TransportConfig."""
    sinks: list[GazeSink] = []
    if cfg.stdout_jsonl:
        sinks.append(StdoutJsonlSink())
    if cfg.jsonl_path:
        sinks.append(FileJsonlSink(cfg.jsonl_path))
    if cfg.udp_host:
        sinks.append(UdpGazeSink(host=cfg.udp_host, port=cfg.udp_port))
    if cfg.tcp_host:
        sinks.append(TcpGazeServerSink(host=cfg.tcp_host, port=cfg.tcp_port))
    if cfg.serial_port:
        sinks.append(
            SerialGazeSink(
                port=cfg.serial_port,
                baudrate=cfg.serial_baud,
                binary=cfg.serial_binary,
            )
        )
    return CompositeGazeSink(sinks)


__all__ = [
    "CompositeGazeSink",
    "FileJsonlSink",
    "GazeSink",
    "SerialGazeSink",
    "StdoutJsonlSink",
    "TcpGazeServerSink",
    "UdpGazeSink",
    "build_sinks",
]
