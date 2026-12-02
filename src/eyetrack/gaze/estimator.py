"""Canthus-anchored relative eye movement and head-pose-compensated gaze estimation."""

from __future__ import annotations

import math

import numpy as np

from eyetrack.config import GazeConfig
from eyetrack.contracts import EyeObservation, GazeEstimate, HeadPose
from eyetrack.gaze.calibration import CalibrationModel
from eyetrack.gaze.filters import GazeFilter2D, create_gaze_filter


def compute_eye_socket_uv(obs: EyeObservation) -> tuple[float, float]:
    """Express pupil center in scale-, translation-, and roll-invariant eye-socket coords.

    Sign convention:
      - u > 0: pupil displaced toward user's right
      - v > 0: pupil displaced upward (toward forehead)
    """
    inner = np.asarray(obs.inner_corner_px, dtype=np.float64)
    outer = np.asarray(obs.outer_corner_px, dtype=np.float64)
    pupil = np.asarray(obs.pupil_px, dtype=np.float64)

    # In raw unmirrored camera frames facing the user:
    #   - Right eye (33 outer, 133 inner): outer - inner points image-left = user's RIGHT
    #   - Left eye (362 inner, 263 outer): inner - outer points image-left = user's RIGHT
    #   - Monocular close-up: outer - inner (normalized horizontal axis)
    if obs.eye_id == "left":
        axis_vec = inner - outer
    else:
        axis_vec = outer - inner

    width = float(np.linalg.norm(axis_vec))
    if width <= 1e-4:
        return 0.0, 0.0

    ex = axis_vec / width
    # Rotate ex into image-upward direction (-y in image coords when ex points (-1, 0))
    if ex[0] <= 0.0:
        ey = np.array([-ex[1], ex[0]], dtype=np.float64)
    else:
        # Handle mirrored/monocular horizontal axis where ex points (+1, 0)
        ey = np.array([ex[1], -ex[0]], dtype=np.float64)

    center = 0.5 * (inner + outer)
    rel = pupil - center
    u = float(np.dot(rel, ex) / width)
    v = float(np.dot(rel, ey) / width)
    return u, v


class GazeEstimator:
    """Estimates binocular/monocular gaze angles (theta_x, theta_y) with head compensation."""

    def __init__(
        self,
        config: GazeConfig,
        *,
        calibration: CalibrationModel | None = None,
        gaze_filter: GazeFilter2D | None = None,
    ) -> None:
        self._cfg = config
        self._calibration = calibration
        self._filter = gaze_filter or create_gaze_filter(config)
        self._neutral_u = float(config.neutral_offset_u)
        self._neutral_v = float(config.neutral_offset_v)
        self._last_valid_gaze: GazeEstimate | None = None

    @property
    def calibration(self) -> CalibrationModel | None:
        return self._calibration

    @calibration.setter
    def calibration(self, model: CalibrationModel | None) -> None:
        self._calibration = model

    def set_neutral_offset(self, u0: float, v0: float) -> None:
        self._neutral_u = float(u0)
        self._neutral_v = float(v0)

    def reset_filter(self) -> None:
        self._filter.reset()

    def _uv_to_eye_angles(self, u: float, v: float) -> tuple[float, float]:
        scale = self._cfg.inter_canthal_width_mm / max(self._cfg.eyeball_radius_mm, 1.0)
        du = (u - self._neutral_u) * scale
        dv = (v - self._neutral_v) * scale
        yaw_deg = math.degrees(math.asin(float(np.clip(du, -0.94, 0.94))))
        pitch_deg = math.degrees(math.asin(float(np.clip(dv, -0.94, 0.94))))
        return yaw_deg, pitch_deg

    def estimate(
        self,
        observations: list[EyeObservation],
        head_pose: HeadPose | None,
        *,
        timestamp_ns: int,
        occluded: bool = False,
    ) -> GazeEstimate:
        """Fuse eye observations and optional 3D head pose into filtered GazeEstimate."""
        usable = [obs for obs in observations if obs.detected and not obs.occluded and obs.confidence > 0.05]

        if occluded or not usable:
            # Hold last valid gaze position instead of jumping to (0, 0) during blinks/occlusion
            if self._last_valid_gaze is not None:
                held = self._last_valid_gaze
                return GazeEstimate(
                    theta_x=held.theta_x,
                    theta_y=held.theta_y,
                    raw_theta_x=held.raw_theta_x,
                    raw_theta_y=held.raw_theta_y,
                    eye_yaw_deg=held.eye_yaw_deg,
                    eye_pitch_deg=held.eye_pitch_deg,
                    normalized_uv=held.normalized_uv,
                    pupil_px=held.pupil_px,
                    confidence=0.0,
                    screen_px=held.screen_px,
                )
            return GazeEstimate(confidence=0.0)

        weights = np.array([obs.confidence for obs in usable], dtype=np.float64)
        w_sum = float(np.sum(weights))
        if w_sum <= 1e-6:
            weights = np.ones(len(usable), dtype=np.float64)
            w_sum = float(len(usable))

        uvs = [compute_eye_socket_uv(obs) for obs in usable]
        u_avg = float(sum(w * uv[0] for w, uv in zip(weights, uvs)) / w_sum)
        v_avg = float(sum(w * uv[1] for w, uv in zip(weights, uvs)) / w_sum)

        px_avg = float(sum(w * obs.pupil_px[0] for w, obs in zip(weights, usable)) / w_sum)
        py_avg = float(sum(w * obs.pupil_px[1] for w, obs in zip(weights, usable)) / w_sum)
        conf_avg = float(sum(w * obs.confidence for w, obs in zip(weights, usable)) / w_sum)

        # Penalize confidence slightly if only 1 of 2 binocular eyes is visible
        if len(observations) == 2 and len(usable) == 1:
            conf_avg *= 0.65

        eye_yaw, eye_pitch = self._uv_to_eye_angles(u_avg, v_avg)

        raw_tx = eye_yaw
        raw_ty = eye_pitch
        if self._cfg.head_pose_compensation and head_pose is not None and head_pose.valid:
            raw_tx += self._cfg.head_comp_gain_x * head_pose.yaw_deg
            raw_ty += self._cfg.head_comp_gain_y * head_pose.pitch_deg

        filt_tx, filt_ty = self._filter.filter(raw_tx, raw_ty, timestamp_ns)

        screen_px: tuple[float, float] | None = None
        if self._calibration is not None:
            screen_px = self._calibration.predict(filt_tx, filt_ty)

        est = GazeEstimate(
            theta_x=filt_tx,
            theta_y=filt_ty,
            raw_theta_x=raw_tx,
            raw_theta_y=raw_ty,
            eye_yaw_deg=eye_yaw,
            eye_pitch_deg=eye_pitch,
            normalized_uv=(u_avg, v_avg),
            pupil_px=(px_avg, py_avg),
            confidence=float(np.clip(conf_avg, 0.0, 1.0)),
            screen_px=screen_px,
        )
        self._last_valid_gaze = est
        return est
