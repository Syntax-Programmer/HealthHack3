"""Adaptive EAR blink state machine, occlusion gating, and fixation detector."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from eyetrack.config import EventsConfig
from eyetrack.contracts import EyeObservation, GazeEvent


@dataclass(slots=True)
class EyeEventState:
    """Per-frame blink, occlusion, and fixation output."""

    eye_open: bool
    occluded: bool
    ear: float
    ear_baseline: float
    event: GazeEvent
    fixating: bool


class BlinkAndOcclusionDetector:
    """Detects blinks, long blinks, double blinks, and temporary tracking occlusion."""

    def __init__(self, config: EventsConfig, *, use_blendshapes: bool = False) -> None:
        self._cfg = config
        self._use_blendshapes = use_blendshapes
        self._open_ear_history: deque[float] = deque(maxlen=90)
        self._ear_baseline: float = 0.28

        self._is_closed = False
        self._close_start_ns: int = 0
        self._long_blink_fired = False
        self._last_blink_reopen_ns: int | None = None
        self._occlusion_streak: int = 0

    @property
    def ear_baseline(self) -> float:
        return self._ear_baseline

    def _effective_ear(self, observations: list[EyeObservation]) -> tuple[float, float, bool]:
        """Compute robust EAR, combined confidence, and occlusion flag across eyes."""
        if not observations:
            return 0.0, 0.0, True

        valid_obs = [o for o in observations if o.detected and not o.occluded]
        if not valid_obs:
            return 0.0, 0.0, True

        ears = [o.ear for o in valid_obs if o.ear > 0.0]
        confs = [o.confidence for o in valid_obs]
        if not ears:
            return 0.0, 0.0, True

        # Asymmetric single-eye occlusion guard: if one eye is clearly open and the other failed,
        # rely on the visible eye rather than triggering a false binocular blink.
        if len(observations) == 2 and len(valid_obs) == 1:
            mean_ear = ears[0]
            mean_conf = confs[0] * 0.65
        else:
            mean_ear = float(np.mean(ears))
            mean_conf = float(np.mean(confs))

        # Optional blendshape reinforcement when MediaPipe blendshapes are enabled
        if self._use_blendshapes:
            bs_vals = [o.blink_blendshape for o in valid_obs if o.blink_blendshape is not None]
            if bs_vals:
                avg_blink_prob = float(np.mean(bs_vals))
                if avg_blink_prob > 0.65:
                    mean_ear = min(mean_ear, self._ear_baseline * 0.50)

        # Note: intentionally closed eyes drop confidence in classical pupil stage (pupil hidden),
        # so only treat as occlusion when face/contour landmarks themselves vanished (detected=False)
        # or EAR is absent.
        occluded = len(valid_obs) == 0
        return mean_ear, mean_conf, occluded

    def update(
        self,
        observations: list[EyeObservation],
        *,
        face_detected: bool,
        timestamp_ns: int,
    ) -> tuple[bool, bool, float, GazeEvent]:
        """Update blink/occlusion state and return (eye_open, occluded, ear, event)."""
        if not face_detected:
            self._occlusion_streak += 1
            if self._occlusion_streak >= self._cfg.occlusion_hold_frames:
                self._reset_blink_cycle()
            return False, True, 0.0, "none"

        ear, conf, obs_occluded = self._effective_ear(observations)
        if obs_occluded:
            self._occlusion_streak += 1
            if self._occlusion_streak >= self._cfg.occlusion_hold_frames:
                self._reset_blink_cycle()
            return False, True, ear, "none"

        self._occlusion_streak = 0

        close_thresh = min(self._cfg.ear_abs_close, self._ear_baseline * self._cfg.ear_close_ratio)
        open_thresh = max(self._cfg.ear_abs_open, self._ear_baseline * self._cfg.ear_open_ratio)
        # Ensure strict hysteresis even with small baseline
        if open_thresh <= close_thresh:
            open_thresh = close_thresh + 0.03

        event: GazeEvent = "none"

        if not self._is_closed:
            if ear < close_thresh:
                self._is_closed = True
                self._close_start_ns = timestamp_ns
                self._long_blink_fired = False
            else:
                # Adapt baseline only on confident clearly-open frames
                if conf >= self._cfg.occlusion_confidence_threshold and ear >= open_thresh * 0.9:
                    self._open_ear_history.append(ear)
                    if len(self._open_ear_history) >= 5:
                        self._ear_baseline = float(np.percentile(self._open_ear_history, 75.0))
        else:
            closed_ms = (timestamp_ns - self._close_start_ns) / 1e6
            if not self._long_blink_fired and closed_ms >= self._cfg.long_blink_ms:
                self._long_blink_fired = True
                event = "long_blink"

            if ear > open_thresh:
                self._is_closed = False
                if not self._long_blink_fired and closed_ms >= self._cfg.min_blink_ms:
                    if (
                        self._last_blink_reopen_ns is not None
                        and ((timestamp_ns - self._last_blink_reopen_ns) / 1e6)
                        <= self._cfg.double_blink_window_ms
                    ):
                        event = "double_blink"
                        self._last_blink_reopen_ns = None
                    else:
                        event = "blink"
                        self._last_blink_reopen_ns = timestamp_ns
                self._long_blink_fired = False

        eye_open = not self._is_closed
        return eye_open, False, ear, event

    def _reset_blink_cycle(self) -> None:
        self._is_closed = False
        self._long_blink_fired = False
        self._last_blink_reopen_ns = None


class FixationDetector:
    """Dispersion-threshold fixation detector (I-DT) over filtered gaze angles."""

    def __init__(self, config: EventsConfig) -> None:
        self._disp_deg = float(config.fixation_dispersion_deg)
        self._min_dur_ms = float(config.fixation_min_duration_ms)
        self._window: deque[tuple[int, float, float]] = deque()
        self._fixating = False

    @property
    def is_fixating(self) -> bool:
        return self._fixating

    def update(
        self,
        theta_x: float,
        theta_y: float,
        *,
        timestamp_ns: int,
        eye_open: bool,
        occluded: bool,
    ) -> GazeEvent:
        """Update fixation window and emit 'fixation_start' / 'fixation_end' transitions."""
        if not eye_open or occluded:
            self._window.clear()
            if self._fixating:
                self._fixating = False
                return "fixation_end"
            return "none"

        self._window.append((timestamp_ns, float(theta_x), float(theta_y)))
        cutoff_ns = timestamp_ns - int(self._min_dur_ms * 1_000_000)

        # Keep samples spanning at least min_dur_ms while trimming much older history
        while len(self._window) > 2 and self._window[1][0] < cutoff_ns:
            self._window.popleft()

        if len(self._window) < 2:
            return "none"

        span_ms = (self._window[-1][0] - self._window[0][0]) / 1e6
        if span_ms < self._min_dur_ms:
            return "none"

        xs = [p[1] for p in self._window]
        ys = [p[2] for p in self._window]
        dispersion = max(max(xs) - min(xs), max(ys) - min(ys))

        if dispersion <= self._disp_deg:
            if not self._fixating:
                self._fixating = True
                return "fixation_start"
        else:
            if self._fixating:
                self._fixating = False
                # Keep only latest sample to start tracking potential next fixation
                latest = self._window[-1]
                self._window.clear()
                self._window.append(latest)
                return "fixation_end"
            # Trim oldest sample so window advances with saccade
            self._window.popleft()

        return "none"
