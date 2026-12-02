"""Abstract GazeSink interface and composite broadcaster."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable

from eyetrack.contracts import GazePacket


class GazeSink(ABC):
    """Output transport destination for GazePacket messages."""

    @abstractmethod
    def open(self) -> None:
        """Initialize transport resources."""

    @abstractmethod
    def publish(self, packet: GazePacket) -> None:
        """Emit a single GazePacket."""

    @abstractmethod
    def close(self) -> None:
        """Close transport resources cleanly."""


class CompositeGazeSink(GazeSink):
    """Fan-out broadcaster forwarding packets to multiple sinks."""

    def __init__(self, sinks: Iterable[GazeSink]) -> None:
        self._sinks = list(sinks)

    def add(self, sink: GazeSink) -> None:
        self._sinks.append(sink)

    def open(self) -> None:
        for sink in self._sinks:
            sink.open()

    def publish(self, packet: GazePacket) -> None:
        for sink in self._sinks:
            sink.publish(packet)

    def close(self) -> None:
        for sink in self._sinks:
            sink.close()
