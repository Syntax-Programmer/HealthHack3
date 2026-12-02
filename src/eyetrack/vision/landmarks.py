"""MediaPipe Tasks FaceLandmarker wrapper and anatomical eye landmark geometry."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import mediapipe as mp
import numpy as np

# Verified against mediapipe.tasks.vision.FaceLandmarksConnections (v1.2.3):
# Subject's RIGHT eye (appears on image-left in raw unmirrored camera frames)
RIGHT_EYE_CONTOUR_IDX = (
    33, 7, 163, 144, 145, 153, 154, 155,
    133, 173, 157, 158, 159, 160, 161, 246,
)
RIGHT_EYE_OUTER_IDX = 33
RIGHT_EYE_INNER_IDX = 133
RIGHT_EYE_VERT_PAIRS = ((159, 145), (158, 153), (160, 144))
RIGHT_IRIS_CENTER_IDX = 468
RIGHT_IRIS_RING_IDX = (469, 470, 471, 472)

# Subject's LEFT eye (appears on image-right in raw unmirrored camera frames)
LEFT_EYE_CONTOUR_IDX = (
    362, 382, 381, 380, 374, 373, 390, 249,
    263, 466, 388, 387, 386, 385, 384, 398,
)
LEFT_EYE_INNER_IDX = 362
LEFT_EYE_OUTER_IDX = 263
LEFT_EYE_VERT_PAIRS = ((386, 374), (385, 380), (387, 373))
LEFT_IRIS_CENTER_IDX = 473
LEFT_IRIS_RING_IDX = (474, 475, 476, 477)

# Rigid facial landmarks for 3D PnP head pose estimation
PNP_LANDMARK_INDICES = (1, 168, 33, 263, 61, 291, 152)


@dataclass(slots=True)
class EyeLandmarks:
    """Extracted eye landmarks scaled to target image coordinates."""

    eye_id: str
    inner_corner_px: tuple[float, float]
    outer_corner_px: tuple[float, float]
    contour_px: np.ndarray
    iris_center_px: tuple[float, float]
    iris_radius_px: float
    ear: float
    blink_blendshape: float | None = None


@dataclass(slots=True)
class FaceLandmarksFrame:
    """Complete per-frame facial landmark outputs decoupled from MediaPipe objects."""

    detected: bool
    right_eye: EyeLandmarks | None = None
    left_eye: EyeLandmarks | None = None
    pnp_points_px: np.ndarray | None = None
    normalized_landmarks: np.ndarray | None = None  # shape (478, 3)


def compute_ear(
    points_xy: np.ndarray,
    inner_idx: int,
    outer_idx: int,
    vert_pairs: tuple[tuple[int, int], ...],
) -> float:
    """Compute scale-invariant Eye Aspect Ratio (EAR)."""
    horiz = float(np.linalg.norm(points_xy[outer_idx] - points_xy[inner_idx]))
    if horiz <= 1e-4:
        return 0.0
    vert_sum = 0.0
    for top_i, bot_i in vert_pairs:
        vert_sum += float(np.linalg.norm(points_xy[top_i] - points_xy[bot_i]))
    return (vert_sum / len(vert_pairs)) / horiz


def extract_face_landmarks_from_array(
    norm_landmarks: np.ndarray,
    *,
    target_width: int,
    target_height: int,
    blendshapes: dict[str, float] | None = None,
) -> FaceLandmarksFrame:
    """Convert normalized (478, 3) landmarks into EyeLandmarks and PnP points at target scale."""
    if norm_landmarks.shape[0] < 478:
        return FaceLandmarksFrame(detected=False)

    pts_xy = np.empty((norm_landmarks.shape[0], 2), dtype=np.float32)
    pts_xy[:, 0] = norm_landmarks[:, 0] * float(target_width)
    pts_xy[:, 1] = norm_landmarks[:, 1] * float(target_height)

    def _build_eye(
        eye_id: str,
        contour_idx: tuple[int, ...],
        inner_idx: int,
        outer_idx: int,
        vert_pairs: tuple[tuple[int, int], ...],
        iris_center_idx: int,
        iris_ring_idx: tuple[int, ...],
        blink_bs_name: str,
    ) -> EyeLandmarks:
        iris_c = pts_xy[iris_center_idx]
        ring_pts = pts_xy[list(iris_ring_idx)]
        iris_r = float(np.mean(np.linalg.norm(ring_pts - iris_c[None, :], axis=1)))
        ear = compute_ear(pts_xy, inner_idx, outer_idx, vert_pairs)
        bs_val = blendshapes.get(blink_bs_name) if blendshapes else None
        return EyeLandmarks(
            eye_id=eye_id,
            inner_corner_px=(float(pts_xy[inner_idx, 0]), float(pts_xy[inner_idx, 1])),
            outer_corner_px=(float(pts_xy[outer_idx, 0]), float(pts_xy[outer_idx, 1])),
            contour_px=pts_xy[list(contour_idx)].copy(),
            iris_center_px=(float(iris_c[0]), float(iris_c[1])),
            iris_radius_px=max(2.0, iris_r),
            ear=ear,
            blink_blendshape=bs_val,
        )

    right_eye = _build_eye(
        "right",
        RIGHT_EYE_CONTOUR_IDX,
        RIGHT_EYE_INNER_IDX,
        RIGHT_EYE_OUTER_IDX,
        RIGHT_EYE_VERT_PAIRS,
        RIGHT_IRIS_CENTER_IDX,
        RIGHT_IRIS_RING_IDX,
        "eyeBlinkRight",
    )
    left_eye = _build_eye(
        "left",
        LEFT_EYE_CONTOUR_IDX,
        LEFT_EYE_INNER_IDX,
        LEFT_EYE_OUTER_IDX,
        LEFT_EYE_VERT_PAIRS,
        LEFT_IRIS_CENTER_IDX,
        LEFT_IRIS_RING_IDX,
        "eyeBlinkLeft",
    )
    pnp_pts = pts_xy[list(PNP_LANDMARK_INDICES)].copy()

    return FaceLandmarksFrame(
        detected=True,
        right_eye=right_eye,
        left_eye=left_eye,
        pnp_points_px=pnp_pts,
        normalized_landmarks=norm_landmarks,
    )


class MediaPipeFaceTracker:
    """Wrapper around MediaPipe Tasks FaceLandmarker with monotonic timestamp safety."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        running_mode: str = "video",
        min_face_detection_confidence: float = 0.5,
        min_face_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        use_blendshapes: bool = False,
        delegate: str = "cpu",
    ) -> None:
        self._model_path = Path(model_path)
        self._running_mode = running_mode
        self._min_det = min_face_detection_confidence
        self._min_pres = min_face_presence_confidence
        self._min_track = min_tracking_confidence
        self._use_blendshapes = use_blendshapes
        self._delegate = delegate
        self._landmarker: mp.tasks.vision.FaceLandmarker | None = None
        self._last_ts_ms: int = -1
        self._t0_ns: int = time.monotonic_ns()

    def open(self) -> None:
        if self._landmarker is not None:
            return
        if not self._model_path.exists():
            raise FileNotFoundError(f"FaceLandmarker model not found: {self._model_path}")

        BaseOptions = mp.tasks.BaseOptions
        FaceLandmarker = mp.tasks.vision.FaceLandmarker
        FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
        RunningMode = mp.tasks.vision.RunningMode

        mode = RunningMode.VIDEO if self._running_mode == "video" else RunningMode.IMAGE
        delegate = (
            BaseOptions.Delegate.GPU if self._delegate.lower() == "gpu" else BaseOptions.Delegate.CPU
        )
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=str(self._model_path),
                delegate=delegate,
            ),
            running_mode=mode,
            num_faces=1,
            min_face_detection_confidence=self._min_det,
            min_face_presence_confidence=self._min_pres,
            min_tracking_confidence=self._min_track,
            output_face_blendshapes=self._use_blendshapes,
            output_facial_transformation_matrixes=False,
        )
        self._landmarker = FaceLandmarker.create_from_options(options)
        self._last_ts_ms = -1
        self._t0_ns = time.monotonic_ns()

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> MediaPipeFaceTracker:
        self.open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def detect(
        self,
        rgb_image: np.ndarray,
        *,
        timestamp_mono_ns: int | None = None,
        target_width: int | None = None,
        target_height: int | None = None,
    ) -> FaceLandmarksFrame:
        """Run FaceLandmarker on rgb_image and project landmarks to target dimensions."""
        if self._landmarker is None:
            self.open()
        assert self._landmarker is not None

        h_proc, w_proc = rgb_image.shape[:2]
        out_w = target_width if target_width else w_proc
        out_h = target_height if target_height else h_proc

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
        if self._running_mode == "video":
            now_ns = timestamp_mono_ns if timestamp_mono_ns is not None else time.monotonic_ns()
            raw_ms = max(0, int((now_ns - self._t0_ns) // 1_000_000))
            ts_ms = max(self._last_ts_ms + 1, raw_ms)
            self._last_ts_ms = ts_ms
            result = self._landmarker.detect_for_video(mp_image, ts_ms)
        else:
            result = self._landmarker.detect(mp_image)

        if not result.face_landmarks:
            return FaceLandmarksFrame(detected=False)

        face = result.face_landmarks[0]
        arr = np.array([(lm.x, lm.y, lm.z) for lm in face], dtype=np.float32)

        bs_dict: dict[str, float] | None = None
        if self._use_blendshapes and result.face_blendshapes:
            bs_dict = {cat.category_name: float(cat.score) for cat in result.face_blendshapes[0]}

        return extract_face_landmarks_from_array(
            arr,
            target_width=out_w,
            target_height=out_h,
            blendshapes=bs_dict,
        )
