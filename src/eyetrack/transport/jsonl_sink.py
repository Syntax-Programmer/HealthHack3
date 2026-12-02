"""JSONL stdout and file sinks for GazePacket logging and pipe streaming."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import TextIO

from eyetrack.contracts import GazePacket
from eyetrack.transport.base import GazeSink


class StdoutJsonlSink(GazeSink):
    """Writes compact JSONL GazePackets to stdout."""

    def open(self) -> None:
        return None

    def publish(self, packet: GazePacket) -> None:
        sys.stdout.write(packet.to_json() + "\n")
        sys.stdout.flush()

    def close(self) -> None:
        return None


class FileJsonlSink(GazeSink):
    """Appends/writes newline-delimited GazePackets to a JSONL file."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._fh: TextIO | None = None

    def open(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self._path.open("w", encoding="utf-8", buffering=1)

    def publish(self, packet: GazePacket) -> None:
        if self._fh is not None:
            self._fh.write(packet.to_json() + "\n")

    def close(self) -> None:
        if self._fh is not None:
            self._fh.flush()
            self._fh.close()
            self._fh = None
