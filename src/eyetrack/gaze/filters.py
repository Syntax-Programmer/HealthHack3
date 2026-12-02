"""Temporal gaze filters: One-Euro, Constant-Velocity Kalman, EMA, and Identity."""

from __future__ import annotations

from abc import ABC, abstractmethod
import math

import numpy as np

from eyetrack.config import GazeConfig


class GazeFilter2D(ABC):
    """Abstract 2D signal filter operating on (x, y) with monotonic nanosecond timestamps."""

    @abstractmethod
    def filter(self, x: float, y: float, timestamp_ns: int) -> tuple[float, float]:
        """Filter incoming 2D coordinate and return smoothed (x, y)."""

    @abstractmethod
    def reset(self) -> None:
        """Reset filter internal state (e.g., after occlusion)."""


class IdentityFilter2D(GazeFilter2D):
    """Pass-through filter."""

    def filter(self, x: float, y: float, timestamp_ns: int) -> tuple[float, float]:
        return float(x), float(y)

    def reset(self) -> None:
        return None


class EMAFilter2D(GazeFilter2D):
    """Simple Exponential Moving Average 2D filter."""

    def __init__(self, alpha: float = 0.35) -> None:
        self._alpha = float(np.clip(alpha, 0.01, 1.0))
        self._state: tuple[float, float] | None = None

    def filter(self, x: float, y: float, timestamp_ns: int) -> tuple[float, float]:
        if self._state is None:
            self._state = (float(x), float(y))
            return self._state
        a = self._alpha
        sx = a * float(x) + (1.0 - a) * self._state[0]
        sy = a * float(y) + (1.0 - a) * self._state[1]
        self._state = (sx, sy)
        return self._state

    def reset(self) -> None:
        self._state = None


class _OneEuro1D:
    """Casiez et al. (CHI 2012) adaptive low-pass filter for low-jitter fixations & fast saccades."""

    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float) -> None:
        self._min_cutoff = float(min_cutoff)
        self._beta = float(beta)
        self._d_cutoff = float(d_cutoff)
        self._x_prev: float | None = None
        self._dx_prev: float = 0.0

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-4))
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def filter(self, x: float, dt: float) -> float:
        if self._x_prev is None:
            self._x_prev = float(x)
            self._dx_prev = 0.0
            return float(x)

        dx = (float(x) - self._x_prev) / dt
        a_d = self._alpha(self._d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        cutoff = self._min_cutoff + self._beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * float(x) + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0


class OneEuroFilter2D(GazeFilter2D):
    """2D One-Euro filter with variable-dt handling."""

    def __init__(
        self,
        min_cutoff: float = 1.2,
        beta: float = 0.04,
        d_cutoff: float = 1.0,
    ) -> None:
        self._fx = _OneEuro1D(min_cutoff, beta, d_cutoff)
        self._fy = _OneEuro1D(min_cutoff, beta, d_cutoff)
        self._last_ts_ns: int | None = None

    def filter(self, x: float, y: float, timestamp_ns: int) -> tuple[float, float]:
        if self._last_ts_ns is None:
            self._last_ts_ns = timestamp_ns
            return self._fx.filter(x, 1.0 / 30.0), self._fy.filter(y, 1.0 / 30.0)
        dt = float(np.clip((timestamp_ns - self._last_ts_ns) / 1e9, 1e-4, 0.5))
        self._last_ts_ns = timestamp_ns
        return self._fx.filter(x, dt), self._fy.filter(y, dt)

    def reset(self) -> None:
        self._fx.reset()
        self._fy.reset()
        self._last_ts_ns = None


class KalmanFilter2D(GazeFilter2D):
    """Constant-velocity 4-state [x, y, vx, vy] Kalman filter."""

    def __init__(self, process_noise: float = 0.05, measurement_noise: float = 0.35) -> None:
        self._q = float(process_noise)
        self._r = float(measurement_noise)
        self._x: np.ndarray | None = None
        self._P: np.ndarray | None = None
        self._H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        self._R = np.eye(2, dtype=np.float64) * self._r
        self._last_ts_ns: int | None = None

    def filter(self, x: float, y: float, timestamp_ns: int) -> tuple[float, float]:
        z = np.array([float(x), float(y)], dtype=np.float64)
        if self._x is None or self._P is None or self._last_ts_ns is None:
            self._x = np.array([z[0], z[1], 0.0, 0.0], dtype=np.float64)
            self._P = np.eye(4, dtype=np.float64)
            self._last_ts_ns = timestamp_ns
            return float(z[0]), float(z[1])

        dt = float(np.clip((timestamp_ns - self._last_ts_ns) / 1e9, 1e-4, 0.5))
        self._last_ts_ns = timestamp_ns

        F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        dt2 = dt * dt
        dt3 = dt2 * dt * 0.5
        dt4 = dt2 * dt2 * 0.25
        Q = self._q * np.array(
            [
                [dt4, 0.0, dt3, 0.0],
                [0.0, dt4, 0.0, dt3],
                [dt3, 0.0, dt2, 0.0],
                [0.0, dt3, 0.0, dt2],
            ],
            dtype=np.float64,
        )

        # Predict
        x_pred = F @ self._x
        P_pred = F @ self._P @ F.T + Q

        # Update
        y_res = z - (self._H @ x_pred)
        S = self._H @ P_pred @ self._H.T + self._R
        K = P_pred @ self._H.T @ np.linalg.inv(S)
        self._x = x_pred + K @ y_res
        self._P = (np.eye(4, dtype=np.float64) - K @ self._H) @ P_pred
        return float(self._x[0]), float(self._x[1])

    def reset(self) -> None:
        self._x = None
        self._P = None
        self._last_ts_ns = None


def create_gaze_filter(cfg: GazeConfig) -> GazeFilter2D:
    """Instantiate the configured temporal gaze filter."""
    if cfg.filter_type == "one_euro":
        return OneEuroFilter2D(
            min_cutoff=cfg.one_euro_min_cutoff,
            beta=cfg.one_euro_beta,
            d_cutoff=cfg.one_euro_d_cutoff,
        )
    if cfg.filter_type == "ema":
        return EMAFilter2D(alpha=cfg.ema_alpha)
    if cfg.filter_type == "kalman":
        return KalmanFilter2D(
            process_noise=cfg.kalman_process_noise,
            measurement_noise=cfg.kalman_measurement_noise,
        )
    return IdentityFilter2D()
