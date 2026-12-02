"""Lightweight real-time eye-tracking system for desktop and embedded Linux."""

from eyetrack.config import TrackerConfig, load_config
from eyetrack.contracts import (
    CalibrationProfile,
    EyeObservation,
    FramePacket,
    GazeEstimate,
    GazeEvent,
    GazePacket,
    HeadPose,
    TrackingResult,
)

__all__ = [
    "CalibrationProfile",
    "EyeObservation",
    "FramePacket",
    "GazeEstimate",
    "GazeEvent",
    "GazePacket",
    "HeadPose",
    "TrackerConfig",
    "TrackingResult",
    "load_config",
]

__version__ = "0.1.0"
