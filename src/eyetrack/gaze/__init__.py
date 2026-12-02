"""Gaze estimation, temporal filtering, blink/occlusion events, and calibration."""

from eyetrack.gaze.calibration import CalibrationModel, generate_calibration_targets
from eyetrack.gaze.estimator import GazeEstimator, compute_eye_socket_uv
from eyetrack.gaze.events import BlinkAndOcclusionDetector, EyeEventState, FixationDetector
from eyetrack.gaze.filters import (
    EMAFilter2D,
    GazeFilter2D,
    IdentityFilter2D,
    KalmanFilter2D,
    OneEuroFilter2D,
    create_gaze_filter,
)

__all__ = [
    "BlinkAndOcclusionDetector",
    "CalibrationModel",
    "EMAFilter2D",
    "EyeEventState",
    "FixationDetector",
    "GazeEstimator",
    "GazeFilter2D",
    "IdentityFilter2D",
    "KalmanFilter2D",
    "OneEuroFilter2D",
    "compute_eye_socket_uv",
    "create_gaze_filter",
    "generate_calibration_targets",
]
