"""Interactive OpenCV 5/9-point screen calibration UI and live verification."""

from __future__ import annotations

from pathlib import Path
import time

import cv2
import numpy as np

from eyetrack.gaze.calibration import CalibrationModel, generate_calibration_targets
from eyetrack.pipeline.engine import EyeTrackingEngine


def run_interactive_calibration(
    engine: EyeTrackingEngine,
    *,
    points: int = 9,
    screen_width: int = 1280,
    screen_height: int = 720,
    user_id: str = "user_01",
    model_type: str = "poly2",
    output_path: str | Path = "profiles/user_01.json",
    settle_ms: int = 650,
    collect_ms: int = 1200,
    fullscreen: bool = False,
) -> CalibrationModel:
    """Guide user through N calibration dots, fit poly2 model, and persist CalibrationProfile."""
    targets_norm = generate_calibration_targets(points=points)
    win_name = "EyeTrack Calibration"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    if fullscreen:
        cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    else:
        cv2.resizeWindow(win_name, screen_width, screen_height)

    gaze_samples: list[tuple[float, float]] = []
    screen_targets: list[tuple[float, float]] = []

    gen = engine.iter_results()
    try:
        # Warm-up prompt until user presses SPACE or wait briefly
        for _, res in gen:
            canvas = np.full((screen_height, screen_width, 3), 24, dtype=np.uint8)
            cv2.putText(
                canvas,
                f"{points}-Point Eye Calibration: Look at each target dot. Press SPACE to start (Q to abort).",
                (40, screen_height // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (220, 220, 230),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                f"Tracking conf={res.packet.confidence:.2f} | Press R to recenter neutral",
                (40, screen_height // 2 + 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (120, 220, 140),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow(win_name, canvas)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                break
            if key == ord("r"):
                engine.recenter_neutral()
            if key == ord("q") or key == 27:
                raise KeyboardInterrupt("Calibration aborted by user")

        # Collect per target
        for idx, (nx, ny) in enumerate(targets_norm):
            tx_px = nx * screen_width
            ty_px = ny * screen_height
            t_start = time.monotonic()
            pt_gaze: list[tuple[float, float]] = []

            for _, res in gen:
                elapsed_ms = (time.monotonic() - t_start) * 1000.0
                canvas = np.full((screen_height, screen_width, 3), 24, dtype=np.uint8)

                progress = np.clip((elapsed_ms - settle_ms) / max(collect_ms, 1), 0.0, 1.0)
                radius = int(round(22 - 10 * progress))
                dot_color = (80, 180, 255) if elapsed_ms < settle_ms else (0, 230, 120)

                cv2.circle(canvas, (int(tx_px), int(ty_px)), radius, dot_color, -1, cv2.LINE_AA)
                cv2.circle(canvas, (int(tx_px), int(ty_px)), 4, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.putText(
                    canvas,
                    f"Target {idx + 1}/{len(targets_norm)}",
                    (30, 36),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (200, 200, 210),
                    1,
                    cv2.LINE_AA,
                )
                cv2.imshow(win_name, canvas)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    raise KeyboardInterrupt("Calibration aborted by user")

                if elapsed_ms >= settle_ms and res.packet.eye_open and res.packet.confidence >= 0.35:
                    pt_gaze.append((res.gaze.raw_theta_x, res.gaze.raw_theta_y))

                if elapsed_ms >= (settle_ms + collect_ms):
                    break

            if not pt_gaze:
                raise RuntimeError(f"No valid gaze samples collected at calibration target {idx + 1}")

            med_x = float(np.median([p[0] for p in pt_gaze]))
            med_y = float(np.median([p[1] for p in pt_gaze]))
            gaze_samples.append((med_x, med_y))
            screen_targets.append((tx_px, ty_px))

        cal = CalibrationModel.fit(
            gaze_samples,
            screen_targets,
            screen_width_px=screen_width,
            screen_height_px=screen_height,
            user_id=user_id,
            model=model_type,
        )
        cal.save(output_path)
        engine.gaze_estimator.calibration = cal
        return cal
    finally:
        cv2.destroyWindow(win_name)
