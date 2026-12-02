"""Camera acquisition abstractions, zero-backlog frame slot, and hardware/synthetic sources."""

from eyetrack.capture.base import AsyncCaptureRunner, CameraSource, LatestFrameSlot, apply_frame_transforms
from eyetrack.capture.synthetic import SyntheticEyeFrameSpec, SyntheticEyeSource
from eyetrack.capture.v4l2_camera import OpenCVCameraSource
from eyetrack.capture.video_file import VideoFileSource

__all__ = [
    "AsyncCaptureRunner",
    "CameraSource",
    "LatestFrameSlot",
    "OpenCVCameraSource",
    "SyntheticEyeFrameSpec",
    "SyntheticEyeSource",
    "VideoFileSource",
    "apply_frame_transforms",
]
