"""Pluggable vision compute kernels with optional ARMv8 NEON C shared-library offload."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Protocol

import numpy as np


class VisionKernelBackend(Protocol):
    """Interface for low-level eye-ROI compute kernels."""

    name: str

    def timm_barth_score_map(
        self,
        grad_x: np.ndarray,
        grad_y: np.ndarray,
        grad_mag: np.ndarray,
        candidate_mask: np.ndarray,
        min_grad_ratio: float = 0.3,
    ) -> np.ndarray:
        """Return HxW float32 radial gradient dot-product objective map."""


class NumpyVisionBackend:
    """Vectorized NumPy implementation portable across x86_64 and ARM Cortex-A53."""

    name = "numpy"

    def timm_barth_score_map(
        self,
        grad_x: np.ndarray,
        grad_y: np.ndarray,
        grad_mag: np.ndarray,
        candidate_mask: np.ndarray,
        min_grad_ratio: float = 0.3,
    ) -> np.ndarray:
        h, w = grad_x.shape
        score_map = np.zeros((h, w), dtype=np.float32)

        # Keep only informative iris/pupil boundary gradients inside the eye mask
        masked_mag = grad_mag * (candidate_mask > 0)
        nonzero = masked_mag[masked_mag > 0]
        if nonzero.size < 6:
            return score_map

        thresh = float(np.mean(nonzero) + min_grad_ratio * np.std(nonzero))
        gy_idx, gx_idx = np.nonzero(masked_mag >= thresh)
        if gx_idx.size < 6:
            gy_idx, gx_idx = np.nonzero(masked_mag > 0)
        if gx_idx.size == 0:
            return score_map

        cy_idx, cx_idx = np.nonzero(candidate_mask > 0)
        if cx_idx.size == 0:
            return score_map

        # Normalize strong gradient vectors (M,)
        mags = grad_mag[gy_idx, gx_idx] + 1e-6
        gx_u = (grad_x[gy_idx, gx_idx] / mags).astype(np.float32)
        gy_u = (grad_y[gy_idx, gx_idx] / mags).astype(np.float32)

        # Vectorized displacement matrix: (N_cand, M_grad)
        dx = gx_idx[None, :].astype(np.float32) - cx_idx[:, None].astype(np.float32)
        dy = gy_idx[None, :].astype(np.float32) - cy_idx[:, None].astype(np.float32)
        dist = np.hypot(dx, dy)
        valid = dist > 1.0
        inv_dist = np.where(valid, 1.0 / np.maximum(dist, 1.0), 0.0)

        dx *= inv_dist
        dy *= inv_dist

        # Dark-iris-in-bright-sclera polarity: outward gradient matches outward displacement
        dot = np.maximum(0.0, dx * gx_u[None, :] + dy * gy_u[None, :])
        scores = np.mean(dot * dot, axis=1)
        score_map[cy_idx, cx_idx] = scores.astype(np.float32)
        return score_map


class NeonCtypesBackend:
    """Optional C/ARMv8 NEON shared library backend (libeyetrack_neon.so)."""

    name = "neon_c"

    def __init__(self, lib_path: str | Path) -> None:
        self._lib = ctypes.CDLL(str(lib_path))
        self._fn = self._lib.eyetrack_timm_barth_f32
        self._fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),  # grad_x
            ctypes.POINTER(ctypes.c_float),  # grad_y
            ctypes.POINTER(ctypes.c_float),  # grad_mag
            ctypes.POINTER(ctypes.c_uint8),  # candidate_mask
            ctypes.c_int,  # width
            ctypes.c_int,  # height
            ctypes.c_float,  # min_grad_ratio
            ctypes.POINTER(ctypes.c_float),  # out_scores
        ]
        self._fn.restype = ctypes.c_int

    def timm_barth_score_map(
        self,
        grad_x: np.ndarray,
        grad_y: np.ndarray,
        grad_mag: np.ndarray,
        candidate_mask: np.ndarray,
        min_grad_ratio: float = 0.3,
    ) -> np.ndarray:
        gx = np.ascontiguousarray(grad_x, dtype=np.float32)
        gy = np.ascontiguousarray(grad_y, dtype=np.float32)
        gm = np.ascontiguousarray(grad_mag, dtype=np.float32)
        mask = np.ascontiguousarray(candidate_mask, dtype=np.uint8)
        h, w = gx.shape
        out = np.zeros((h, w), dtype=np.float32)
        rc = self._fn(
            gx.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            gy.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            gm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            w,
            h,
            float(min_grad_ratio),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise RuntimeError(f"libeyetrack_neon failed with code {rc}")
        return out


def select_vision_backend(preference: str = "auto") -> VisionKernelBackend:
    """Resolve the requested vision kernel backend with safe NumPy fallback."""
    if preference in ("auto", "neon_c"):
        candidate_paths = [
            Path(__file__).resolve().parent / "libeyetrack_neon.so",
            Path("/usr/local/lib/libeyetrack_neon.so"),
        ]
        for lib_path in candidate_paths:
            if lib_path.exists():
                try:
                    return NeonCtypesBackend(lib_path)
                except OSError:
                    if preference == "neon_c":
                        raise
        if preference == "neon_c":
            raise FileNotFoundError(
                "Requested kernel_accelerator='neon_c' but libeyetrack_neon.so was not found"
            )
    return NumpyVisionBackend()
