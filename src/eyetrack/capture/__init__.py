"""Camera acquisition abstractions, zero-backlog frame slot, and hardware/network/synthetic sources."""

from eyetrack.capture.base import AsyncCaptureRunner, CameraSource, LatestFrameSlot, apply_frame_transforms
from eyetrack.capture.factory import build_camera_source, resolve_backend
from eyetrack.capture.network import HttpSnapshotSource, MjpegHttpSource, MjpegStreamParser
from eyetrack.capture.synthetic import SyntheticEyeFrameSpec, SyntheticEyeSource
from eyetrack.capture.v4l2_camera import OpenCVCameraSource
from eyetrack.capture.video_file import VideoFileSource
from eyetrack.capture.webcam import LocalCameraSource

__all__ = [
    "AsyncCaptureRunner",
    "CameraSource",
    "HttpSnapshotSource",
    "LatestFrameSlot",
    "LocalCameraSource",
    "MjpegHttpSource",
    "MjpegStreamParser",
    "OpenCVCameraSource",
    "SyntheticEyeFrameSpec",
    "SyntheticEyeSource",
    "VideoFileSource",
    "apply_frame_transforms",
    "build_camera_source",
    "resolve_backend",
]
