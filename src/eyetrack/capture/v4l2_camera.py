"""Backward-compatible alias: the OpenCV camera source now lives in ``eyetrack.capture.webcam``."""

from eyetrack.capture.webcam import LocalCameraSource

OpenCVCameraSource = LocalCameraSource

__all__ = ["OpenCVCameraSource"]
