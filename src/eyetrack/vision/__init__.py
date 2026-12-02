"""Vision modules: preprocessing, MediaPipe landmarks, hybrid pupil localization, head pose."""

from eyetrack.vision.head_pose import CANONICAL_FACE_3D_MM, HeadPoseEstimator, rotation_matrix_to_head_angles
from eyetrack.vision.landmarks import (
    EyeLandmarks,
    FaceLandmarksFrame,
    MediaPipeFaceTracker,
    compute_ear,
    extract_face_landmarks_from_array,
)
from eyetrack.vision.preprocess import (
    PreparedFrame,
    extract_eye_roi,
    normalize_eye_contrast,
    prepare_processing_frame,
    suppress_specular_glints,
)
from eyetrack.vision.pupil import HybridPupilLocalizer
from eyetrack.vision.wearable_eye import WearableMonocularEyeDetector

__all__ = [
    "CANONICAL_FACE_3D_MM",
    "EyeLandmarks",
    "FaceLandmarksFrame",
    "HeadPoseEstimator",
    "HybridPupilLocalizer",
    "MediaPipeFaceTracker",
    "PreparedFrame",
    "WearableMonocularEyeDetector",
    "compute_ear",
    "extract_eye_roi",
    "extract_face_landmarks_from_array",
    "normalize_eye_contrast",
    "prepare_processing_frame",
    "rotation_matrix_to_head_angles",
    "suppress_specular_glints",
]
