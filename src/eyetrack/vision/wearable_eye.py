"""Standalone classical CV monocular eye tracker for wearable/IR spectacle cameras."""

from __future__ import annotations

import cv2
import numpy as np

from eyetrack.contracts import EyeObservation
from eyetrack.vision.preprocess import suppress_specular_glints


def _uint8_percentiles(gray: np.ndarray, q_low: float = 0.3, q_mid: float = 50.0) -> tuple[float, float]:
    """Compute exact uint8 percentiles via 256-bin histogram (O(N) without sorting)."""
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    cdf = np.cumsum(hist)
    total = float(cdf[-1])
    if total <= 0.0:
        return 0.0, 0.0
    low_val = float(np.searchsorted(cdf, (q_low / 100.0) * total))
    mid_val = float(np.searchsorted(cdf, (q_mid / 100.0) * total))
    return low_val, mid_val


class WearableMonocularEyeDetector:
    """Classical CV pupil & blink detector for close-up eye cameras without full-face framing."""

    def __init__(
        self,
        *,
        glint_suppression: bool = True,
        min_pupil_area_ratio: float = 0.004,
        max_pupil_area_ratio: float = 0.18,
    ) -> None:
        self._glint_suppression = glint_suppression
        self._min_area_ratio = min_pupil_area_ratio
        self._max_area_ratio = max_pupil_area_ratio
        self._last_center: tuple[float, float] | None = None
        self._last_radius: float = 12.0
        self._baseline_area: float | None = None

    def detect(self, gray_frame: np.ndarray) -> EyeObservation:
        """Detect pupil ellipse, circularity confidence, and eyelid openness proxy."""
        h, w = gray_frame.shape[:2]
        frame_area = float(h * w)
        if frame_area <= 0:
            return EyeObservation(eye_id="monocular", detected=False, occluded=True)

        # Check strided image texture to detect full occlusion quickly without full-array float copy
        sample = gray_frame[::2, ::2] if min(h, w) >= 64 else gray_frame
        if float(np.std(sample)) < 8.0:
            return EyeObservation(
                eye_id="monocular",
                detected=False,
                confidence=0.0,
                occluded=True,
                ear=0.05,
                method="classical_monocular_occluded",
            )

        # Try local search window first for speed/stability, fallback to downscaled full-frame search
        obs = None
        if self._last_center is not None:
            search_r = max(40, int(round(self._last_radius * 5.0)))
            x0 = max(0, int(round(self._last_center[0] - search_r)))
            y0 = max(0, int(round(self._last_center[1] - search_r)))
            x1 = min(w, int(round(self._last_center[0] + search_r)))
            y1 = min(h, int(round(self._last_center[1] + search_r)))
            if (x1 - x0) >= 24 and (y1 - y0) >= 24:
                obs = self._detect_in_region(
                    gray_frame[y0:y1, x0:x1],
                    offset=(x0, y0),
                    full_area=frame_area,
                    full_shape=(w, h),
                )

        if obs is None or not obs.detected:
            # Downscale large full frames (> 320px wide) during global re-acquisition for ARM efficiency
            if w > 320:
                scale = 320.0 / float(w)
                sw, sh = 320, max(24, int(round(h * scale)))
                small = cv2.resize(gray_frame, (sw, sh), interpolation=cv2.INTER_AREA)
                obs_small = self._detect_in_region(
                    small,
                    offset=(0, 0),
                    full_area=float(sw * sh),
                    full_shape=(sw, sh),
                )
                if obs_small.detected:
                    inv = 1.0 / scale
                    obs = EyeObservation(
                        eye_id="monocular",
                        detected=True,
                        pupil_px=(obs_small.pupil_px[0] * inv, obs_small.pupil_px[1] * inv),
                        iris_center_px=(obs_small.iris_center_px[0] * inv, obs_small.iris_center_px[1] * inv),
                        iris_radius_px=obs_small.iris_radius_px * inv,
                        pupil_radius_px=obs_small.pupil_radius_px * inv,
                        inner_corner_px=(w * 0.2, h * 0.5),
                        outer_corner_px=(w * 0.8, h * 0.5),
                        ear=obs_small.ear,
                        confidence=obs_small.confidence,
                        occluded=False,
                        roi_bbox=(0, 0, w, h),
                        method=obs_small.method,
                    )
                else:
                    obs = obs_small
            else:
                obs = self._detect_in_region(
                    gray_frame,
                    offset=(0, 0),
                    full_area=frame_area,
                    full_shape=(w, h),
                )

        if obs.detected:
            self._last_center = obs.pupil_px
            self._last_radius = max(4.0, obs.pupil_radius_px)
        return obs

    def _detect_in_region(
        self,
        region: np.ndarray,
        *,
        offset: tuple[int, int],
        full_area: float,
        full_shape: tuple[int, int],
    ) -> EyeObservation:
        ox, oy = offset
        full_w, full_h = full_shape
        clean = (
            suppress_specular_glints(region)
            if (self._glint_suppression and region.size <= 32_000)
            else region
        )
        blurred = cv2.GaussianBlur(clean, (5, 5), 1.0)

        # Fast O(N) uint8 histogram percentiles: pupil occupies ~0.3%-5% of close-up eye frames.
        p_dark, p50 = _uint8_percentiles(blurred, 0.3, 50.0)
        contrast = p50 - p_dark
        if contrast < 20.0:
            # Low dark-vs-sclera contrast indicates blink closure or occlusion
            return EyeObservation(
                eye_id="monocular",
                detected=False,
                inner_corner_px=(full_w * 0.2, full_h * 0.5),
                outer_corner_px=(full_w * 0.8, full_h * 0.5),
                ear=0.10,
                confidence=0.1,
                occluded=False,
                method="classical_monocular_closed",
            )

        min_area = max(12.0, self._min_area_ratio * full_area)
        max_area = self._max_area_ratio * full_area

        best_score = -1.0
        best_center = (0.0, 0.0)
        best_radius = 0.0
        best_area = 0.0
        best_aspect = 1.0

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        for frac in (0.24, 0.34):
            thresh_val = p_dark + frac * contrast
            binary = (blurred <= thresh_val).astype(np.uint8) * 255
            binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for cnt in contours:
                area = float(cv2.contourArea(cnt))
                if area < min_area or area > max_area:
                    continue
                perim = float(cv2.arcLength(cnt, True))
                if perim <= 1e-3:
                    continue
                circularity = float(4.0 * np.pi * area / (perim * perim))
                if circularity < 0.45:
                    continue

                if len(cnt) >= 5:
                    (cx, cy), (ma, mb), _ = cv2.fitEllipse(cnt)
                    major = max(ma, mb, 1e-3)
                    minor = max(min(ma, mb), 1e-3)
                    aspect = minor / major
                    radius = 0.25 * (ma + mb)
                else:
                    m = cv2.moments(cnt)
                    if m["m00"] <= 1e-5:
                        continue
                    cx = float(m["m10"] / m["m00"])
                    cy = float(m["m01"] / m["m00"])
                    aspect = circularity
                    radius = float(np.sqrt(area / np.pi))

                if aspect < 0.35:
                    continue

                # Contrast check against region median
                y_lo = max(0, int(cy) - 2)
                y_hi = min(blurred.shape[0], int(cy) + 3)
                x_lo = max(0, int(cx) - 2)
                x_hi = min(blurred.shape[1], int(cx) + 3)
                mean_inside = float(np.mean(blurred[y_lo:y_hi, x_lo:x_hi]))
                local_contrast = float(np.clip((p50 - mean_inside) / 80.0, 0.0, 1.0))

                prior_bonus = 1.0
                if self._last_center is not None:
                    dist = float(np.hypot((ox + cx) - self._last_center[0], (oy + cy) - self._last_center[1]))
                    prior_bonus = 0.7 + 0.3 * float(np.exp(-0.5 * (dist / max(full_w * 0.15, 10.0)) ** 2))

                score = circularity * aspect * (0.4 + 0.6 * local_contrast) * prior_bonus
                if score > best_score:
                    best_score = score
                    best_center = (ox + float(cx), oy + float(cy))
                    best_radius = float(radius)
                    best_area = area
                    best_aspect = aspect

        if best_score < 0.25:
            return EyeObservation(
                eye_id="monocular",
                detected=False,
                inner_corner_px=(full_w * 0.2, full_h * 0.5),
                outer_corner_px=(full_w * 0.8, full_h * 0.5),
                ear=0.11,
                confidence=0.1,
                occluded=False,
                method="classical_monocular_none",
            )

        if self._baseline_area is None:
            self._baseline_area = best_area
        elif best_area > 0.75 * self._baseline_area:
            self._baseline_area = 0.95 * self._baseline_area + 0.05 * best_area

        area_openness = float(np.clip(best_area / max(self._baseline_area, 1.0), 0.2, 1.2))
        synthetic_ear = float(np.clip(0.32 * min(1.0, area_openness) * (0.5 + 0.5 * best_aspect), 0.08, 0.36))
        conf = float(np.clip(best_score, 0.1, 0.98))

        return EyeObservation(
            eye_id="monocular",
            detected=True,
            pupil_px=best_center,
            iris_center_px=best_center,
            iris_radius_px=best_radius * 2.2,
            pupil_radius_px=best_radius,
            inner_corner_px=(full_w * 0.2, full_h * 0.5),
            outer_corner_px=(full_w * 0.8, full_h * 0.5),
            ear=synthetic_ear,
            confidence=conf,
            occluded=False,
            roi_bbox=(ox, oy, region.shape[1], region.shape[0]),
            method="classical_monocular",
        )
