"""Image preprocessing: independent resolution scaling, ROI cropping, CLAHE, and glint removal."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(slots=True)
class PreparedFrame:
    """Frame prepared at processing resolution alongside native grayscale for precision ROIs."""

    native_gray: np.ndarray
    proc_gray: np.ndarray
    proc_rgb: np.ndarray | None
    native_width: int
    native_height: int
    proc_width: int
    proc_height: int


def to_grayscale(image: np.ndarray, is_monochrome: bool = False) -> np.ndarray:
    """Convert BGR or monochrome input image to contiguous uint8 grayscale."""
    if is_monochrome or image.ndim == 2:
        return image
    if image.shape[2] == 1:
        return image[:, :, 0]
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def to_rgb(image: np.ndarray, is_monochrome: bool = False) -> np.ndarray:
    """Convert BGR or monochrome input image to SRGB uint8 for MediaPipe."""
    if is_monochrome or image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.shape[2] == 1:
        return cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def prepare_processing_frame(
    image: np.ndarray,
    *,
    is_monochrome: bool,
    target_width: int,
    target_height: int,
    need_rgb: bool = True,
) -> PreparedFrame:
    """Prepare processing-resolution frame independently of camera capture resolution."""
    native_h, native_w = image.shape[:2]
    proc_w = target_width if target_width > 0 else native_w
    proc_h = target_height if target_height > 0 else native_h

    native_gray = to_grayscale(image, is_monochrome=is_monochrome)

    if proc_w != native_w or proc_h != native_h:
        interp = cv2.INTER_AREA if (proc_w < native_w or proc_h < native_h) else cv2.INTER_LINEAR
        proc_img = cv2.resize(image, (proc_w, proc_h), interpolation=interp)
        proc_gray = to_grayscale(proc_img, is_monochrome=is_monochrome)
    else:
        proc_img = image
        proc_gray = native_gray

    proc_rgb = to_rgb(proc_img, is_monochrome=is_monochrome) if need_rgb else None
    return PreparedFrame(
        native_gray=native_gray,
        proc_gray=proc_gray,
        proc_rgb=proc_rgb,
        native_width=native_w,
        native_height=native_h,
        proc_width=proc_w,
        proc_height=proc_h,
    )


def extract_eye_roi(
    gray: np.ndarray,
    contour_px: np.ndarray,
    *,
    pad_x_ratio: float = 0.25,
    pad_y_ratio: float = 0.65,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    """Crop padded grayscale eye ROI and build eyelid-interior binary mask."""
    h_img, w_img = gray.shape[:2]
    xs = contour_px[:, 0]
    ys = contour_px[:, 1]
    min_x, max_x = float(np.min(xs)), float(np.max(xs))
    min_y, max_y = float(np.min(ys)), float(np.max(ys))

    bw = max(8.0, max_x - min_x)
    bh = max(4.0, max_y - min_y)
    pad_x = bw * pad_x_ratio
    pad_y = max(bh * pad_y_ratio, bw * 0.22)

    x0 = max(0, int(np.floor(min_x - pad_x)))
    y0 = max(0, int(np.floor(min_y - pad_y)))
    x1 = min(w_img, int(np.ceil(max_x + pad_x)))
    y1 = min(h_img, int(np.ceil(max_y + pad_y)))

    roi = gray[y0:y1, x0:x1]
    rh, rw = roi.shape[:2]
    mask = np.zeros((rh, rw), dtype=np.uint8)
    local_poly = np.round(contour_px - np.array([x0, y0], dtype=np.float32)).astype(np.int32)
    cv2.fillPoly(mask, [local_poly], 255)
    return roi, mask, (x0, y0, max(1, x1 - x0), max(1, y1 - y0))


def suppress_specular_glints(roi_gray: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Suppress localized bright corneal glints using local median-contrast detection + inpainting."""
    if roi_gray.size < 16:
        return roi_gray
    region = roi_gray[mask > 0] if (mask is not None and np.any(mask > 0)) else roi_gray.ravel()
    if region.size < 16:
        return roi_gray

    # Localized glints spike sharply above their 7x7 median neighborhood (even inside dark iris/pupil),
    # whereas smooth bright sclera matches its local median.
    ksize = 7 if min(roi_gray.shape[:2]) >= 9 else 5
    local_med = cv2.medianBlur(roi_gray, ksize)
    spike = roi_gray.astype(np.int16) - local_med.astype(np.int16)
    glint_mask = ((spike >= 35) & (roi_gray >= 140)).astype(np.uint8) * 255
    if mask is not None:
        glint_mask = cv2.bitwise_and(glint_mask, mask)

    n_glint = int(np.count_nonzero(glint_mask))
    if n_glint == 0 or n_glint > int(0.10 * region.size):
        return roi_gray

    glint_mask = cv2.dilate(glint_mask, np.ones((3, 3), dtype=np.uint8), iterations=1)
    return cv2.inpaint(roi_gray, glint_mask, 2, cv2.INPAINT_TELEA)


def normalize_eye_contrast(
    roi_gray: np.ndarray,
    *,
    clahe: cv2.CLAHE | None = None,
    clip_limit: float = 2.0,
) -> np.ndarray:
    """Enhance local iris/sclera contrast in a small eye ROI."""
    if roi_gray.size == 0:
        return roi_gray
    worker = clahe or cv2.createCLAHE(clipLimit=max(0.5, clip_limit), tileGridSize=(4, 4))
    return worker.apply(roi_gray)
