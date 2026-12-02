"""Polynomial gaze-to-screen calibration model and P-1 §6.3 JSON profile persistence."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from eyetrack.contracts import CalibrationProfile


def generate_calibration_targets(
    points: int = 9,
    margin: float = 0.10,
) -> list[tuple[float, float]]:
    """Return normalized (0..1) target coordinates for 5- or 9-point screen calibration."""
    lo = float(margin)
    hi = 1.0 - lo
    mid = 0.5
    if points == 5:
        return [
            (mid, mid),
            (lo, lo),
            (hi, lo),
            (hi, hi),
            (lo, hi),
        ]
    if points == 9:
        return [
            (mid, mid),
            (lo, lo),
            (mid, lo),
            (hi, lo),
            (hi, mid),
            (hi, hi),
            (mid, hi),
            (lo, hi),
            (lo, mid),
        ]
    raise ValueError(f"Unsupported calibration point count {points}; expected 5 or 9")


def _design_matrix(theta_x: np.ndarray, theta_y: np.ndarray, model: str) -> np.ndarray:
    ones = np.ones_like(theta_x, dtype=np.float64)
    if model == "poly1":
        return np.column_stack([ones, theta_x, theta_y])
    if model == "poly2":
        return np.column_stack(
            [ones, theta_x, theta_y, theta_x * theta_x, theta_x * theta_y, theta_y * theta_y]
        )
    raise ValueError(f"Unsupported calibration model {model!r}; expected 'poly1' or 'poly2'")


def _unstandardize_poly1(
    a: np.ndarray,
    mx: float,
    sx: float,
    my: float,
    sy: float,
) -> list[float]:
    c1 = float(a[1] / sx)
    c2 = float(a[2] / sy)
    c0 = float(a[0] - a[1] * mx / sx - a[2] * my / sy)
    return [c0, c1, c2]


def _unstandardize_poly2(
    a: np.ndarray,
    mx: float,
    sx: float,
    my: float,
    sy: float,
) -> list[float]:
    a0, a1, a2, a3, a4, a5 = [float(v) for v in a]
    c5 = a5 / (sy * sy)
    c4 = a4 / (sx * sy)
    c3 = a3 / (sx * sx)
    c2 = a2 / sy - 2.0 * a5 * my / (sy * sy) - a4 * mx / (sx * sy)
    c1 = a1 / sx - 2.0 * a3 * mx / (sx * sx) - a4 * my / (sx * sy)
    c0 = (
        a0
        - a1 * mx / sx
        - a2 * my / sy
        + a3 * (mx * mx) / (sx * sx)
        + a4 * (mx * my) / (sx * sy)
        + a5 * (my * my) / (sy * sy)
    )
    return [c0, c1, c2, c3, c4, c5]


class CalibrationModel:
    """Fits and evaluates ridge-stabilized polynomial mappings (theta_x, theta_y) -> (px, py)."""

    def __init__(self, profile: CalibrationProfile, *, clamp_to_screen: bool = True) -> None:
        if profile.model not in ("poly1", "poly2"):
            raise ValueError(f"Unsupported calibration model: {profile.model!r}")
        expected_len = 3 if profile.model == "poly1" else 6
        if len(profile.coefficients_x) != expected_len or len(profile.coefficients_y) != expected_len:
            raise ValueError(
                f"Model {profile.model!r} expects {expected_len} coefficients per axis"
            )
        self._profile = profile
        self._clamp = clamp_to_screen
        self._cx = np.asarray(profile.coefficients_x, dtype=np.float64)
        self._cy = np.asarray(profile.coefficients_y, dtype=np.float64)

    @property
    def profile(self) -> CalibrationProfile:
        return self._profile

    def predict(self, theta_x: float, theta_y: float) -> tuple[float, float]:
        tx = float(theta_x)
        ty = float(theta_y)
        if self._profile.model == "poly1":
            feats = np.array([1.0, tx, ty], dtype=np.float64)
        else:
            feats = np.array([1.0, tx, ty, tx * tx, tx * ty, ty * ty], dtype=np.float64)

        px = float(np.dot(feats, self._cx))
        py = float(np.dot(feats, self._cy))
        if self._clamp:
            w = float(self._profile.screen["width_px"])
            h = float(self._profile.screen["height_px"])
            px = float(np.clip(px, 0.0, max(0.0, w - 1.0)))
            py = float(np.clip(py, 0.0, max(0.0, h - 1.0)))
        return px, py

    @classmethod
    def fit(
        cls,
        gaze_samples: Sequence[tuple[float, float]],
        screen_targets: Sequence[tuple[float, float]],
        *,
        screen_width_px: int,
        screen_height_px: int,
        user_id: str = "user_01",
        model: str = "poly2",
        ridge_alpha: float = 1e-3,
        clamp_to_screen: bool = True,
    ) -> CalibrationModel:
        """Fit a ridge-regularized polynomial mapping and return a CalibrationModel."""
        if len(gaze_samples) != len(screen_targets):
            raise ValueError("gaze_samples and screen_targets must have equal length")
        min_pts = 3 if model == "poly1" else 6
        if len(gaze_samples) < min_pts:
            raise ValueError(f"Model {model!r} requires at least {min_pts} calibration samples")

        g = np.asarray(gaze_samples, dtype=np.float64)
        t = np.asarray(screen_targets, dtype=np.float64)
        tx = g[:, 0]
        ty = g[:, 1]

        mx = float(np.mean(tx))
        my = float(np.mean(ty))
        sx = max(float(np.std(tx)), 1e-3)
        sy = max(float(np.std(ty)), 1e-3)
        ux = (tx - mx) / sx
        uy = (ty - my) / sy

        X_std = _design_matrix(ux, uy, model)
        reg = np.eye(X_std.shape[1], dtype=np.float64) * float(ridge_alpha)
        reg[0, 0] = 0.0  # Do not regularize bias term

        XtX_reg = X_std.T @ X_std + reg
        ax = np.linalg.solve(XtX_reg, X_std.T @ t[:, 0])
        ay = np.linalg.solve(XtX_reg, X_std.T @ t[:, 1])

        if model == "poly1":
            coeffs_x = _unstandardize_poly1(ax, mx, sx, my, sy)
            coeffs_y = _unstandardize_poly1(ay, mx, sx, my, sy)
        else:
            coeffs_x = _unstandardize_poly2(ax, mx, sx, my, sy)
            coeffs_y = _unstandardize_poly2(ay, mx, sx, my, sy)

        X_raw = _design_matrix(tx, ty, model)
        pred_x = X_raw @ np.asarray(coeffs_x, dtype=np.float64)
        pred_y = X_raw @ np.asarray(coeffs_y, dtype=np.float64)
        rmse = float(np.sqrt(np.mean((pred_x - t[:, 0]) ** 2 + (pred_y - t[:, 1]) ** 2)))

        profile = CalibrationProfile(
            user_id=user_id,
            created=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            screen={"width_px": int(screen_width_px), "height_px": int(screen_height_px)},
            model=model,
            coefficients_x=[round(float(v), 8) for v in coeffs_x],
            coefficients_y=[round(float(v), 8) for v in coeffs_y],
            fit_error_px=round(rmse, 3),
        )
        return cls(profile, clamp_to_screen=clamp_to_screen)

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(self._profile.to_json() + "\n", encoding="utf-8")
        return out_path

    @classmethod
    def load(cls, path: str | Path, *, clamp_to_screen: bool = True) -> CalibrationModel:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        profile = CalibrationProfile.from_dict(data)
        return cls(profile, clamp_to_screen=clamp_to_screen)
