"""Synthetic close-up eye generator for deterministic offline testing and benchmarking."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Callable

import cv2
import numpy as np

from eyetrack.capture.base import CameraSource
from eyetrack.contracts import FramePacket


@dataclass(slots=True)
class SyntheticEyeFrameSpec:
    """Ground-truth physical state for a rendered synthetic eye frame."""

    pupil_x: float
    pupil_y: float
    iris_radius: float = 28.0
    pupil_radius: float = 11.0
    eyelid_open: float = 1.0  # 1.0 = open, 0.0 = closed
    glint_offset: tuple[float, float] = (5.0, -4.0)
    occluded: bool = False


def render_synthetic_eye_image(
    width: int,
    height: int,
    spec: SyntheticEyeFrameSpec,
    *,
    monochrome: bool = True,
    noise_std: float = 2.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Render a realistic close-up eye image with sclera, iris, dark pupil, glint, and lids."""
    # Base skin background
    canvas = np.full((height, width), 175.0, dtype=np.float32)

    cx = width * 0.5
    cy = height * 0.5
    eye_rx = width * 0.36
    eye_ry = max(2.0, height * 0.24 * max(0.05, spec.eyelid_open))

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)

    # Smooth sclera ellipse mask
    sclera_dist = ((xx - cx) / eye_rx) ** 2 + ((yy - cy) / eye_ry) ** 2
    sclera_mask = np.clip(1.0 - (sclera_dist - 0.92) * 8.0, 0.0, 1.0)
    # Soft shading across sclera
    sclera_tex = 225.0 - 20.0 * np.clip(sclera_dist, 0.0, 1.0)
    canvas = canvas * (1.0 - sclera_mask) + sclera_tex * sclera_mask

    # Iris + dark pupil inside visible sclera
    d_pupil = np.hypot(xx - spec.pupil_x, yy - spec.pupil_y)
    iris_mask = np.clip(1.0 - (d_pupil - spec.iris_radius) * 0.8, 0.0, 1.0) * sclera_mask
    pupil_mask = np.clip(1.0 - (d_pupil - spec.pupil_radius) * 1.1, 0.0, 1.0) * sclera_mask

    canvas = canvas * (1.0 - iris_mask) + 95.0 * iris_mask
    canvas = canvas * (1.0 - pupil_mask) + 22.0 * pupil_mask

    # Corneal specular glint
    if spec.eyelid_open > 0.25 and not spec.occluded:
        gx = spec.pupil_x + spec.glint_offset[0]
        gy = spec.pupil_y + spec.glint_offset[1]
        glint_d = np.hypot(xx - gx, yy - gy)
        glint_mask = np.exp(-0.5 * (glint_d / 1.8) ** 2) * sclera_mask
        canvas = np.clip(canvas + 220.0 * glint_mask, 0.0, 255.0)

    # Eyelid edge shading
    lid_border = np.exp(-((sclera_dist - 1.0) ** 2) / 0.02)
    canvas = canvas * (1.0 - 0.35 * lid_border)

    if spec.occluded:
        # Simulate hand/card occlusion covering the frame uniformly with low texture
        canvas[:] = 110.0

    canvas = cv2.GaussianBlur(canvas, (3, 3), 0.7)
    if noise_std > 0.0:
        gen = rng or np.random.default_rng(42)
        canvas = canvas + gen.normal(0.0, noise_std, size=canvas.shape).astype(np.float32)

    u8 = np.clip(canvas, 0, 255).astype(np.uint8)
    if monochrome:
        return u8
    return cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)


class SyntheticEyeSource(CameraSource):
    """Configurable synthetic camera source for automated testing without hardware."""

    def __init__(
        self,
        width: int = 320,
        height: int = 240,
        fps: float = 60.0,
        max_frames: int = 0,
        monochrome: bool = True,
        pace: bool = False,
        trajectory_fn: Callable[[int, int, int], SyntheticEyeFrameSpec] | None = None,
    ) -> None:
        self._width = width
        self._height = height
        self._fps = fps
        self._max_frames = max_frames
        self._monochrome = monochrome
        self._pace = pace
        self._trajectory_fn = trajectory_fn
        self.stop_on_none = max_frames > 0
        self._seq = 0
        self._rng = np.random.default_rng(1234)
        self._last_spec: SyntheticEyeFrameSpec | None = None

    @property
    def last_spec(self) -> SyntheticEyeFrameSpec | None:
        return self._last_spec

    def open(self) -> None:
        self._seq = 0

    def read(self) -> FramePacket | None:
        if self._max_frames > 0 and self._seq >= self._max_frames:
            return None
        if self._pace and self._fps > 0:
            time.sleep(1.0 / self._fps)

        if self._trajectory_fn is not None:
            spec = self._trajectory_fn(self._seq, self._width, self._height)
        else:
            t = self._seq / max(self._fps, 1.0)
            px = self._width * 0.5 + 24.0 * math.sin(2.0 * math.pi * 0.6 * t)
            py = self._height * 0.5 + 10.0 * math.cos(2.0 * math.pi * 0.4 * t)
            blink = 0.05 if (self._seq % 90) in (40, 41, 42) else 1.0
            spec = SyntheticEyeFrameSpec(pupil_x=px, pupil_y=py, eyelid_open=blink)

        self._last_spec = spec
        img = render_synthetic_eye_image(
            self._width,
            self._height,
            spec,
            monochrome=self._monochrome,
            rng=self._rng,
        )
        self._seq += 1
        now_mono_ns = time.monotonic_ns()
        return FramePacket(
            seq=self._seq,
            captured_epoch_ms=int(time.time() * 1000),
            captured_mono_ns=now_mono_ns,
            image=img,
            is_monochrome=self._monochrome,
            source_fps=self._fps,
        )

    def close(self) -> None:
        return None

    def actual_properties(self) -> dict[str, Any]:
        return {
            "source": "synthetic",
            "width": self._width,
            "height": self._height,
            "fps": self._fps,
            "monochrome": self._monochrome,
        }
