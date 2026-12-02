"""USB-Serial / UART GazePacket sink for UNO Q <-> STM32U585 Zephyr or host PC."""

from __future__ import annotations

from typing import Any

from eyetrack.contracts import GazePacket
from eyetrack.transport.base import GazeSink


class SerialGazeSink(GazeSink):
    """Streams JSONL or 36-byte CRC8 binary GazePackets over serial/UART."""

    def __init__(
        self,
        port: str,
        *,
        baudrate: int = 115200,
        binary: bool = False,
    ) -> None:
        self._port = port
        self._baudrate = int(baudrate)
        self._binary = binary
        self._serial: Any = None

    def open(self) -> None:
        try:
            import serial  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError(
                "pyserial is required for SerialGazeSink. Install with `pip install pyserial`."
            ) from exc
        self._serial = serial.Serial(self._port, baudrate=self._baudrate, timeout=0, write_timeout=0.05)

    def publish(self, packet: GazePacket) -> None:
        if self._serial is None:
            return
        data = packet.to_binary() if self._binary else (packet.to_json() + "\n").encode("utf-8")
        self._serial.write(data)

    def close(self) -> None:
        if self._serial is not None:
            self._serial.close()
            self._serial = None
