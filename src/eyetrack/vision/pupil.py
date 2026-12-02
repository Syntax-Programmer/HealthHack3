"""Sub-pixel hybrid iris and pupil localization inside eye ROIs."""

from __future__ import annotations

import cv2
import numpy as np

from eyetrack.accelerators.backend import VisionKernelBackend, select_vision_backend
from eyetrack.contracts import EyeObservation, EyeSide
from eyetrack.vision.landmarks import EyeLandmarks
from eyetrack.vision.preprocess import (
    extract_eye_roi,
    normalize_eye_contrast,
    suppress_specular_glints,
)


def _subpixel_quadratic_peak(score_map: np.ndarray, py: int, px: int) -> tuple[float, float]:
    """2D Taylor quadratic interpolation around discrete peak (px, py) with +-0.5 clamp."""
    h, w = score_map.shape
    if px <= 0 or px >= w - 1 or py <= 0 or py >= h - 1:
        return float(px), float(py)

    dx = 0.5 * (float(score_map[py, px + 1]) - float(score_map[py, px - 1]))
    dy = 0.5 * (float(score_map[py + 1, px]) - float(score_map[py - 1, px]))
    dxx = float(score_map[py, px + 1]) - 2.0 * float(score_map[py, px]) + float(score_map[py, px - 1])
    dyy = float(score_map[py + 1, px]) - 2.0 * float(score_map[py, px]) + float(score_map[py - 1, px])

    offset_x = float(np.clip(-dx / dxx, -0.5, 0.5)) if dxx < -1e-6 else 0.0
    offset_y = float(np.clip(-dy / dyy, -0.5, 0.5)) if dyy < -1e-6 else 0.0
    return float(px) + offset_x, float(py) + offset_y


class HybridPupilLocalizer:
    """Fuses MediaPipe eye-contour/iris priors with Timm-Barth gradient and dark-pupil refinement."""

    def __init__(
        self,
        *,
        backend_mode: str = "hybrid",
        roi_compute_width: int = 40,
        glint_suppression: bool = True,
        clahe_clip_limit: float = 2.0,
        kernel_accelerator: str = "auto",
    ) -> None:
        self._backend_mode = backend_mode
        self._roi_compute_width = max(16, int(roi_compute_width))
        self._glint_suppression = glint_suppression
        self._clahe = cv2.createCLAHE(clipLimit=max(0.5, clahe_clip_limit), tileGridSize=(4, 4))
        self._kernel: VisionKernelBackend = select_vision_backend(kernel_accelerator)

    @property
    def kernel_name(self) -> str:
        return self._kernel.name

    def localize(
        self,
        gray_frame: np.ndarray,
        eye_lm: EyeLandmarks,
        *,
        ear_closed_hint: float = 0.16,
    ) -> EyeObservation:
        """Refine iris/pupil location inside the eyelid contour of a single eye."""
        eye_id: EyeSide = eye_lm.eye_id  # type: ignore[assignment]
        if self._backend_mode == "mediapipe_only":
            conf = float(np.clip((eye_lm.ear - ear_closed_hint) / 0.12, 0.15, 0.95))
            return EyeObservation(
                eye_id=eye_id,
                detected=True,
                pupil_px=eye_lm.iris_center_px,
                iris_center_px=eye_lm.iris_center_px,
                iris_radius_px=eye_lm.iris_radius_px,
                pupil_radius_px=eye_lm.iris_radius_px * 0.42,
                inner_corner_px=eye_lm.inner_corner_px,
                outer_corner_px=eye_lm.outer_corner_px,
                contour_px=eye_lm.contour_px,
                ear=eye_lm.ear,
                blink_blendshape=eye_lm.blink_blendshape,
                confidence=conf,
                occluded=False,
                method="mediapipe_only",
            )

        roi, mask, bbox = extract_eye_roi(gray_frame, eye_lm.contour_px)
        x0, y0, rw, rh = bbox
        if rw < 6 or rh < 4 or int(np.count_nonzero(mask)) < 12:
            return EyeObservation(
                eye_id=eye_id,
                detected=False,
                inner_corner_px=eye_lm.inner_corner_px,
                outer_corner_px=eye_lm.outer_corner_px,
                contour_px=eye_lm.contour_px,
                ear=eye_lm.ear,
                blink_blendshape=eye_lm.blink_blendshape,
                confidence=0.0,
                occluded=True,
                roi_bbox=bbox,
                method="roi_too_small",
            )

        # If eyelid is practically closed, avoid trying to fit a pupil on eyelashes
        if eye_lm.ear < ear_closed_hint:
            return EyeObservation(
                eye_id=eye_id,
                detected=True,
                pupil_px=eye_lm.iris_center_px,
                iris_center_px=eye_lm.iris_center_px,
                iris_radius_px=eye_lm.iris_radius_px,
                pupil_radius_px=eye_lm.iris_radius_px * 0.4,
                inner_corner_px=eye_lm.inner_corner_px,
                outer_corner_px=eye_lm.outer_corner_px,
                contour_px=eye_lm.contour_px,
                ear=eye_lm.ear,
                blink_blendshape=eye_lm.blink_blendshape,
                confidence=0.15,
                occluded=False,
                roi_bbox=bbox,
                method="eyelid_closed_prior",
            )

        clean_roi = suppress_specular_glints(roi, mask) if self._glint_suppression else roi
        norm_roi = normalize_eye_contrast(clean_roi, clahe=self._clahe)

        # Downscale ROI to fixed compact width for sub-millisecond Timm-Barth evaluation,
        # while keeping resolution high enough so 1 work pixel <= 2.5 camera pixels.
        effective_width = max(self._roi_compute_width, min(rw, 72)) if rw > 120 else self._roi_compute_width
        scale = min(1.0, float(effective_width) / float(rw))
        cw = max(12, int(round(rw * scale)))
        ch = max(8, int(round(rh * scale)))
        if cw != rw or ch != rh:
            work_img = cv2.resize(norm_roi, (cw, ch), interpolation=cv2.INTER_AREA)
            work_raw = cv2.resize(clean_roi, (cw, ch), interpolation=cv2.INTER_AREA)
            work_mask = cv2.resize(mask, (cw, ch), interpolation=cv2.INTER_NEAREST)
        else:
            work_img = norm_roi
            work_raw = clean_roi
            work_mask = mask

        # Mild smoothing suppresses sensor noise while preserving iris/pupil boundary gradients
        blurred = cv2.GaussianBlur(work_img, (3, 3), 0.7)
        grad_x = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.hypot(grad_x, grad_y)

        # Erode mask to keep outer eyelid contour rim gradients out of the dot-product kernel
        inner_mask = cv2.erode(work_mask, np.ones((3, 3), dtype=np.uint8), iterations=2)
        if int(np.count_nonzero(inner_mask)) < 8:
            inner_mask = cv2.erode(work_mask, np.ones((3, 3), dtype=np.uint8), iterations=1)
        if int(np.count_nonzero(inner_mask)) < 8:
            inner_mask = work_mask

        raw_scores = self._kernel.timm_barth_score_map(grad_x, grad_y, grad_mag, inner_mask)

        # Classic Timm-Barth darkness prior: candidate centers must favor dark iris/pupil pixels
        dark_prior_img = cv2.GaussianBlur(work_raw, (5, 5), 1.2).astype(np.float32)
        dark_weight = np.clip((255.0 - dark_prior_img) / 255.0, 0.05, 1.0)
        score_map = raw_scores * dark_weight

        # Apply soft Gaussian spatial prior around MediaPipe iris landmark in hybrid mode
        mp_cx = (eye_lm.iris_center_px[0] - x0) * (cw / float(rw))
        mp_cy = (eye_lm.iris_center_px[1] - y0) * (ch / float(rh))
        iris_r_work = max(2.5, eye_lm.iris_radius_px * (cw / float(rw)))

        if self._backend_mode == "hybrid":
            yy, xx = np.mgrid[0:ch, 0:cw].astype(np.float32)
            sigma = max(4.0, 1.2 * iris_r_work)
            prior = np.exp(-0.5 * (((xx - mp_cx) ** 2 + (yy - mp_cy) ** 2) / (sigma * sigma)))
            weighted_score = score_map * (0.65 + 0.35 * prior)
        else:
            weighted_score = score_map

        peak_idx = int(np.argmax(weighted_score))
        py, px = divmod(peak_idx, cw)
        peak_score = float(raw_scores[py, px])
        sub_cx, sub_cy = _subpixel_quadratic_peak(weighted_score, py, px)

        # Map Timm-Barth gradient peak back to native/input frame pixels
        grad_pupil_x = x0 + sub_cx * (rw / float(cw))
        grad_pupil_y = y0 + sub_cy * (rh / float(ch))

        # Dark-pupil core refinement in full-resolution ROI within 0.85 * iris radius
        dark_x, dark_y, dark_contrast, est_pupil_r = self._refine_dark_core(
            clean_roi,
            mask,
            center_roi_x=grad_pupil_x - x0,
            center_roi_y=grad_pupil_y - y0,
            iris_radius_px=eye_lm.iris_radius_px,
        )
        dark_pupil_x = x0 + dark_x
        dark_pupil_y = y0 + dark_y

        # Confidence and multi-cue fusion
        dist_mp = float(np.hypot(grad_pupil_x - eye_lm.iris_center_px[0], grad_pupil_y - eye_lm.iris_center_px[1]))
        norm_agree = float(np.exp(-0.5 * (dist_mp / max(eye_lm.iris_radius_px * 0.9, 3.0)) ** 2))
        grad_conf = float(np.clip(peak_score * 3.0, 0.0, 1.0))
        ear_conf = float(np.clip((eye_lm.ear - ear_closed_hint) / 0.11, 0.0, 1.0))

        if self._backend_mode == "classical_only":
            # Full-resolution dark-core ellipse fit dominates when clear pupil contrast is present
            w_grad = 0.35
            w_dark = 0.65 * dark_contrast + 0.15
            w_sum = w_grad + w_dark
            final_x = (w_grad * grad_pupil_x + w_dark * dark_pupil_x) / max(w_sum, 1e-6)
            final_y = (w_grad * grad_pupil_y + w_dark * dark_pupil_y) / max(w_sum, 1e-6)
            conf = float(np.clip(0.45 * grad_conf + 0.35 * dark_contrast + 0.20 * ear_conf, 0.05, 0.98))
        else:
            # Hybrid fusion: rely heavily on full-res dark-pupil fit & gradients when contrast is high,
            # falling back smoothly to MediaPipe iris prior in low-contrast lighting.
            w_grad = 0.25 * (0.4 + 0.6 * grad_conf)
            w_dark = 0.55 * (0.15 + 0.85 * dark_contrast)
            w_mp = 0.25 * (1.0 - 0.65 * dark_contrast) * (0.5 + 0.5 * norm_agree)
            w_sum = w_grad + w_dark + w_mp
            final_x = (
                w_grad * grad_pupil_x
                + w_dark * dark_pupil_x
                + w_mp * eye_lm.iris_center_px[0]
            ) / max(w_sum, 1e-6)
            final_y = (
                w_grad * grad_pupil_y
                + w_dark * dark_pupil_y
                + w_mp * eye_lm.iris_center_px[1]
            ) / max(w_sum, 1e-6)
            conf = float(
                np.clip(
                    0.30 * grad_conf + 0.25 * norm_agree + 0.25 * dark_contrast + 0.20 * ear_conf,
                    0.05,
                    0.99,
                )
            )

        return EyeObservation(
            eye_id=eye_id,
            detected=True,
            pupil_px=(float(final_x), float(final_y)),
            iris_center_px=(float(grad_pupil_x), float(grad_pupil_y)),
            iris_radius_px=float(eye_lm.iris_radius_px),
            pupil_radius_px=float(est_pupil_r),
            inner_corner_px=eye_lm.inner_corner_px,
            outer_corner_px=eye_lm.outer_corner_px,
            contour_px=eye_lm.contour_px,
            ear=eye_lm.ear,
            blink_blendshape=eye_lm.blink_blendshape,
            confidence=conf,
            occluded=False,
            roi_bbox=bbox,
            method=f"{self._backend_mode}_{self._kernel.name}",
        )

    @staticmethod
    def _refine_dark_core(
        roi_gray: np.ndarray,
        mask: np.ndarray,
        *,
        center_roi_x: float,
        center_roi_y: float,
        iris_radius_px: float,
    ) -> tuple[float, float, float, float]:
        """Sub-pixel dark-pupil ellipse/centroid refinement inside iris search annulus."""
        rh, rw = roi_gray.shape[:2]
        search_r = max(3.0, 0.85 * iris_radius_px)
        yy, xx = np.mgrid[0:rh, 0:rw].astype(np.float32)
        in_circle = ((xx - center_roi_x) ** 2 + (yy - center_roi_y) ** 2) <= (search_r * search_r)
        valid = in_circle & (mask > 0)
        vals = roi_gray[valid].astype(np.float32)
        if vals.size < 6:
            return center_roi_x, center_roi_y, 0.0, max(1.5, iris_radius_px * 0.4)

        vals_all = roi_gray[mask > 0].astype(np.float32)
        p85 = float(np.percentile(vals_all, 85.0)) if vals_all.size >= 6 else float(np.percentile(vals, 85.0))
        p05 = float(np.percentile(vals, 5.0))
        iris_mid = float(np.percentile(vals, 70.0))
        contrast = float(np.clip((p85 - p05) / 110.0, 0.0, 1.0))

        thresh_val = p05 + 0.32 * max(0.0, iris_mid - p05)
        bmask = (valid & (roi_gray <= thresh_val)).astype(np.uint8) * 255
        if int(np.count_nonzero(bmask)) >= 9:
            cnts, _ = cv2.findContours(bmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                big = max(cnts, key=cv2.contourArea)
                area = float(cv2.contourArea(big))
                perim = float(cv2.arcLength(big, True))
                circ = (4.0 * np.pi * area / (perim * perim)) if perim > 1e-3 else 0.0
                if len(big) >= 5 and area >= 9.0 and circ >= 0.45:
                    (ex, ey), (ma, mb), _ = cv2.fitEllipse(big)
                    est_r = float(np.clip(0.25 * (ma + mb), 1.5, iris_radius_px * 0.7))
                    if np.hypot(ex - center_roi_x, ey - center_roi_y) <= search_r:
                        return float(ex), float(ey), contrast, est_r

        # Fallback to weighted dark centroid when pupil blob is tiny (e.g. low-res webcam)
        weights = np.clip(iris_mid - roi_gray.astype(np.float32), 0.0, None)
        weights = np.where(valid & (roi_gray <= thresh_val), weights * weights, 0.0)
        w_sum = float(np.sum(weights))
        if w_sum <= 1e-4:
            return center_roi_x, center_roi_y, contrast * 0.3, max(1.5, iris_radius_px * 0.4)

        cx = float(np.sum(xx * weights) / w_sum)
        cy = float(np.sum(yy * weights) / w_sum)
        area = float(np.count_nonzero(weights > 0))
        est_r = float(np.clip(np.sqrt(area / np.pi), 1.5, iris_radius_px * 0.7))
        return cx, cy, contrast, est_r
