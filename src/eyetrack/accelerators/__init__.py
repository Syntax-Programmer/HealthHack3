"""Accelerator backend registry for portable CPU and future ARM NEON kernels."""

from eyetrack.accelerators.backend import (
    NeonCtypesBackend,
    NumpyVisionBackend,
    VisionKernelBackend,
    select_vision_backend,
)

__all__ = [
    "NeonCtypesBackend",
    "NumpyVisionBackend",
    "VisionKernelBackend",
    "select_vision_backend",
]
