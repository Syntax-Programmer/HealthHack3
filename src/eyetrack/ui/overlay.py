"""Lightweight OpenCV diagnostic HUD for real-time eye tracking inspection."""

from __future__ import annotations

import cv2
import numpy as np

from eyetrack.config import DisplayConfig
from eyetrack.contracts import EyeObservation, TrackingResult


def _draw_eye(canvas: np.ndarray, obs: EyeObservation, cfg: DisplayConfig, *, eye_open: bool) -> None:
    if not obs.detected and obs.contour_px is None:
        return

    color = (0, 220, 80) if eye_open and not obs.occluded else (0, 180, 255)
    if obs.occluded:
        color = (0, 60, 240)

    if cfg.show_landmarks and obs.contour_px is not None:
        pts = np.round(obs.contour_px).astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=1, lineType=cv2.LINE_AA)

    if cfg.show_pupil_roi and obs.roi_bbox is not None:
        x, y, w, h = obs.roi_bbox
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (180, 180, 0), 1)

    if obs.detected and obs.confidence > 0.05:
        ix, iy = int(round(obs.iris_center_px[0])), int(round(obs.iris_center_px[1]))
        px, py = int(round(obs.pupil_px[0])), int(round(obs.pupil_px[1]))
        ir = max(2, int(round(obs.iris_radius_px)))
        pr = max(2, int(round(obs.pupil_radius_px)))

        cv2.circle(canvas, (ix, iy), ir, (255, 180, 0), 1, cv2.LINE_AA)
        cv2.circle(canvas, (px, py), pr, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.drawMarker(
            canvas,
            (px, py),
            (255, 0, 255),
            markerType=cv2.MARKER_CROSS,
            markerSize=8,
            thickness=1,
            line_type=cv2.LINE_AA,
        )


def draw_tracking_overlay(
    image: np.ndarray,
    result: TrackingResult,
    cfg: DisplayConfig,
) -> np.ndarray:
    """Render eye contours, refined pupil markers, gaze vector, and telemetry HUD."""
    canvas = (
        cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if image.ndim == 2
        else image.copy()
    )

    eye_open = result.packet.eye_open
    for obs in (result.right_eye, result.left_eye, result.monocular_eye):
        if obs is not None:
            _draw_eye(canvas, obs, cfg, eye_open=eye_open)

    # Draw gaze direction arrow in raw camera space before mirror flip so orientation stays true
    if cfg.show_gaze_vector and result.packet.confidence > 0.05:
        gx, gy = result.packet.pupil_px
        if gx > 0 or gy > 0:
            # theta_x > 0 = user's right = image-left (-x) in raw unmirrored camera frame
            scale = 4.0
            end_x = int(round(gx - result.packet.theta_x * scale))
            end_y = int(round(gy - result.packet.theta_y * scale))
            cv2.arrowedLine(
                canvas,
                (int(round(gx)), int(round(gy))),
                (end_x, end_y),
                (0, 255, 255),
                2,
                cv2.LINE_AA,
                tipLength=0.25,
            )

    if cfg.mirror_preview:
        canvas = cv2.flip(canvas, 1)

    if cfg.show_metrics:
        h, w = canvas.shape[:2]
        # Semi-transparent HUD backdrop
        overlay = canvas.copy()
        cv2.rectangle(overlay, (8, 8), (min(w - 8, 360), 132), (18, 18, 22), -1)
        cv2.addWeighted(overlay, 0.65, canvas, 0.35, 0.0, canvas)

        pkt = result.packet
        hp = result.head_pose
        head_str = (
            f"Head Y/P/R: {hp.yaw_deg:+.1f} / {hp.pitch_deg:+.1f} / {hp.roll_deg:+.1f}"
            if hp is not None and hp.valid
            else "Head: n/a"
        )
        lines = [
            f"Cap: {result.capture_fps:4.1f} FPS | Proc: {result.processing_fps:4.1f} FPS | Lat: {result.latency_ms:4.1f} ms",
            f"Gaze (yaw, pitch): {pkt.theta_x:+5.1f} deg, {pkt.theta_y:+5.1f} deg",
            head_str,
            f"EAR: {result.ear:.3f} | Open: {pkt.eye_open} | Conf: {pkt.confidence:.2f}",
            f"Event: {pkt.event} | Fix: {result.fixating} | Occ: {result.occluded}",
        ]
        for i, line in enumerate(lines):
            color = (0, 235, 130) if i != 4 or pkt.event == "none" else (0, 200, 255)
            cv2.putText(
                canvas,
                line,
                (16, 28 + i * 21),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                color,
                1,
                cv2.LINE_AA,
            )

        if result.gaze.screen_px is not None:
            sx, sy = result.gaze.screen_px
            cv2.putText(
                canvas,
                f"Screen: ({sx:.0f}, {sy:.0f})",
                (16, h - 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 220, 100),
                1,
                cv2.LINE_AA,
            )

    return canvas
