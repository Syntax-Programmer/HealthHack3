"""Real-time EyeTrackingEngine orchestrating capture, CV, gaze estimation, events, and sinks."""

from __future__ import annotations

import logging
from pathlib import Path
import time
from typing import Iterator

import numpy as np

from eyetrack.capture.base import AsyncCaptureRunner, CameraSource
from eyetrack.capture.factory import build_camera_source
from eyetrack.config import TrackerConfig
from eyetrack.contracts import (
    EyeObservation,
    FramePacket,
    GazeEvent,
    GazePacket,
    HeadPose,
    TrackingResult,
)
from eyetrack.gaze.calibration import CalibrationModel
from eyetrack.gaze.estimator import GazeEstimator, compute_eye_socket_uv
from eyetrack.gaze.events import BlinkAndOcclusionDetector, FixationDetector
from eyetrack.pipeline.metrics import RollingMetrics, StageTimer
from eyetrack.transport import CompositeGazeSink, build_sinks
from eyetrack.vision.head_pose import HeadPoseEstimator
from eyetrack.vision.landmarks import FaceLandmarksFrame, MediaPipeFaceTracker
from eyetrack.vision.preprocess import prepare_processing_frame
from eyetrack.vision.pupil import HybridPupilLocalizer
from eyetrack.vision.wearable_eye import WearableMonocularEyeDetector

logger = logging.getLogger(__name__)

__all__ = ["EyeTrackingEngine", "build_camera_source"]


class EyeTrackingEngine:
    """Modular end-to-end eye-tracking pipeline with decoupled capture and processing."""

    def __init__(
        self,
        config: TrackerConfig,
        *,
        source: CameraSource | None = None,
        sink: CompositeGazeSink | None = None,
        face_tracker: MediaPipeFaceTracker | None = None,
    ) -> None:
        self._cfg = config
        self._source = source
        self._owns_source = source is None
        self._sink = sink if sink is not None else build_sinks(config.transport)

        self._face_tracker = face_tracker
        if self._face_tracker is None and config.processing.mode == "binocular_mediapipe":
            self._face_tracker = MediaPipeFaceTracker(
                Path(config.processing.model_path),
                running_mode="video",
                min_face_detection_confidence=config.processing.min_face_detection_confidence,
                min_face_presence_confidence=config.processing.min_face_presence_confidence,
                min_tracking_confidence=config.processing.min_tracking_confidence,
                use_blendshapes=config.processing.use_blendshapes,
                delegate=config.processing.delegate,
            )

        self._pupil_localizer = HybridPupilLocalizer(
            backend_mode=config.processing.pupil_backend,
            roi_compute_width=config.processing.pupil_roi_width,
            glint_suppression=config.processing.glint_suppression,
            clahe_clip_limit=config.processing.clahe_clip_limit,
            kernel_accelerator=config.processing.kernel_accelerator,
        )
        self._wearable_detector = WearableMonocularEyeDetector(
            glint_suppression=config.processing.glint_suppression,
        )
        self._head_pose_estimator = HeadPoseEstimator()

        calibration: CalibrationModel | None = None
        if config.gaze.calibration_profile_path:
            cal_path = Path(config.gaze.calibration_profile_path)
            if cal_path.exists():
                calibration = CalibrationModel.load(cal_path)

        self._gaze_estimator = GazeEstimator(config.gaze, calibration=calibration)
        self._blink_detector = BlinkAndOcclusionDetector(
            config.events,
            use_blendshapes=config.processing.use_blendshapes,
        )
        self._fixation_detector = FixationDetector(config.events)
        self._metrics = RollingMetrics(window_size=120)

        self._capture_runner: AsyncCaptureRunner | None = None
        self._opened = False
        self._proc_count = 0
        self._cached_landmarks: FaceLandmarksFrame | None = None
        self._cached_head_pose: HeadPose | None = None
        self._last_observations: list[EyeObservation] = []

    @property
    def config(self) -> TrackerConfig:
        return self._cfg

    @property
    def gaze_estimator(self) -> GazeEstimator:
        return self._gaze_estimator

    @property
    def metrics(self) -> RollingMetrics:
        return self._metrics

    def open(self) -> None:
        if self._opened:
            return
        if self._face_tracker is not None:
            self._face_tracker.open()
        self._sink.open()
        self._opened = True

    def close(self) -> None:
        if self._capture_runner is not None:
            self._capture_runner.stop()
            self._capture_runner = None
        if self._face_tracker is not None:
            self._face_tracker.close()
        self._sink.close()
        self._opened = False

    def __enter__(self) -> EyeTrackingEngine:
        self.open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def recenter_neutral(self) -> bool:
        """Set current confident eye-socket (u, v) as neutral straight-ahead zero point."""
        usable = [o for o in self._last_observations if o.detected and not o.occluded and o.confidence > 0.25]
        if not usable:
            return False
        uvs = [compute_eye_socket_uv(o) for o in usable]
        u0 = float(np.mean([uv[0] for uv in uvs]))
        v0 = float(np.mean([uv[1] for uv in uvs]))
        self._gaze_estimator.set_neutral_offset(u0, v0)
        self._gaze_estimator.reset_filter()
        return True

    def process_frame(self, packet: FramePacket, *, publish: bool = True) -> TrackingResult:
        """Process a single FramePacket synchronously and return rich TrackingResult."""
        if not self._opened:
            self.open()

        timer = StageTimer()
        need_rgb = self._cfg.processing.mode == "binocular_mediapipe"
        prep = prepare_processing_frame(
            packet.image,
            is_monochrome=packet.is_monochrome,
            target_width=self._cfg.processing.width,
            target_height=self._cfg.processing.height,
            need_rgb=need_rgb,
        )
        timer.mark("preprocess")

        left_obs: EyeObservation | None = None
        right_obs: EyeObservation | None = None
        mono_obs: EyeObservation | None = None
        head_pose: HeadPose | None = None
        face_detected = False

        if self._cfg.processing.mode == "binocular_mediapipe":
            assert self._face_tracker is not None
            assert prep.proc_rgb is not None

            roi_w = prep.native_width if self._cfg.processing.refine_on_full_res else prep.proc_width
            roi_h = prep.native_height if self._cfg.processing.refine_on_full_res else prep.proc_height
            roi_gray = prep.native_gray if self._cfg.processing.refine_on_full_res else prep.proc_gray

            interval = self._cfg.processing.landmark_interval
            need_landmarks = (
                self._cached_landmarks is None
                or not self._cached_landmarks.detected
                or (self._proc_count % interval == 0)
            )
            if need_landmarks:
                lm_frame = self._face_tracker.detect(
                    prep.proc_rgb,
                    timestamp_mono_ns=packet.captured_mono_ns,
                    target_width=roi_w,
                    target_height=roi_h,
                )
                self._cached_landmarks = lm_frame
            else:
                lm_frame = self._cached_landmarks
            timer.mark("landmarks")

            if lm_frame is not None and lm_frame.detected:
                face_detected = True
                ear_hint = self._cfg.events.ear_abs_close
                if lm_frame.right_eye is not None:
                    right_obs = self._pupil_localizer.localize(
                        roi_gray, lm_frame.right_eye, ear_closed_hint=ear_hint
                    )
                if lm_frame.left_eye is not None:
                    left_obs = self._pupil_localizer.localize(
                        roi_gray, lm_frame.left_eye, ear_closed_hint=ear_hint
                    )
                timer.mark("pupil")

                if need_landmarks or self._cached_head_pose is None:
                    head_pose = self._head_pose_estimator.estimate(
                        lm_frame.pnp_points_px,
                        image_width=roi_w,
                        image_height=roi_h,
                    )
                    self._cached_head_pose = head_pose
                else:
                    head_pose = self._cached_head_pose
                timer.mark("head_pose")
            else:
                self._head_pose_estimator.reset()
                self._cached_head_pose = None
                timer.mark("pupil")
                timer.mark("head_pose")

            observations = [o for o in (right_obs, left_obs) if o is not None]
        else:
            # Wearable close-up monocular mode: pure classical CV, zero MediaPipe overhead
            mono_obs = self._wearable_detector.detect(prep.proc_gray)
            if prep.proc_width != prep.native_width or prep.proc_height != prep.native_height:
                sx = float(prep.native_width) / float(prep.proc_width)
                sy = float(prep.native_height) / float(prep.proc_height)
                s_avg = 0.5 * (sx + sy)
                mono_obs.pupil_px = (mono_obs.pupil_px[0] * sx, mono_obs.pupil_px[1] * sy)
                mono_obs.iris_center_px = (mono_obs.iris_center_px[0] * sx, mono_obs.iris_center_px[1] * sy)
                mono_obs.inner_corner_px = (mono_obs.inner_corner_px[0] * sx, mono_obs.inner_corner_px[1] * sy)
                mono_obs.outer_corner_px = (mono_obs.outer_corner_px[0] * sx, mono_obs.outer_corner_px[1] * sy)
                mono_obs.iris_radius_px *= s_avg
                mono_obs.pupil_radius_px *= s_avg
                if mono_obs.roi_bbox is not None:
                    rx, ry, rw, rh = mono_obs.roi_bbox
                    mono_obs.roi_bbox = (
                        int(round(rx * sx)),
                        int(round(ry * sy)),
                        max(1, int(round(rw * sx))),
                        max(1, int(round(rh * sy))),
                    )
            face_detected = mono_obs.detected or not mono_obs.occluded
            observations = [mono_obs]
            timer.mark("pupil")

        self._last_observations = observations
        self._proc_count += 1

        eye_open, occluded, ear, blink_event = self._blink_detector.update(
            observations,
            face_detected=face_detected,
            timestamp_ns=packet.captured_mono_ns,
        )
        gaze = self._gaze_estimator.estimate(
            observations,
            head_pose,
            timestamp_ns=packet.captured_mono_ns,
            occluded=occluded or not eye_open,
        )
        fix_event = self._fixation_detector.update(
            gaze.theta_x,
            gaze.theta_y,
            timestamp_ns=packet.captured_mono_ns,
            eye_open=eye_open,
            occluded=occluded,
        )
        event: GazeEvent = blink_event if blink_event != "none" else fix_event
        timer.mark("gaze_events")

        gaze_packet = GazePacket(
            ts=packet.captured_epoch_ms,
            seq=packet.seq,
            theta_x=gaze.theta_x,
            theta_y=gaze.theta_y,
            pupil_px=gaze.pupil_px,
            confidence=gaze.confidence if eye_open and not occluded else 0.0,
            eye_open=eye_open,
            event=event,
        )
        if publish:
            self._sink.publish(gaze_packet)
        timer.mark("transport")

        done_ns = time.monotonic_ns()
        latency_ms, proc_fps = self._metrics.record_frame(
            packet.captured_mono_ns,
            done_ns,
            timer.timings,
        )
        cap_fps = (
            self._capture_runner.measured_fps
            if self._capture_runner is not None
            else packet.source_fps
        )

        return TrackingResult(
            packet=gaze_packet,
            gaze=gaze,
            head_pose=head_pose,
            left_eye=left_obs,
            right_eye=right_obs,
            monocular_eye=mono_obs,
            ear=ear,
            occluded=occluded,
            fixating=self._fixation_detector.is_fixating,
            capture_fps=cap_fps,
            processing_fps=proc_fps,
            latency_ms=latency_ms,
            stage_timings_ms=timer.timings,
        )

    def iter_results(
        self,
        *,
        max_frames: int = 0,
        timeout_s: float = 1.0,
    ) -> Iterator[tuple[FramePacket, TrackingResult]]:
        """Run threaded capture + processing loop yielding (FramePacket, TrackingResult)."""
        self.open()
        source = self._source if self._source is not None else build_camera_source(self._cfg)
        runner = AsyncCaptureRunner(source, acquisition_fps=self._cfg.camera.acquisition_fps)
        self._capture_runner = runner
        runner.start()

        target_fps = float(self._cfg.processing.target_fps)
        min_proc_period_ns = int(1_000_000_000 / target_fps) if target_fps > 0.0 else 0
        last_seq = 0
        last_proc_ns = 0
        yielded = 0
        stall_timeout_s = float(self._cfg.camera.stall_timeout_s)
        last_frame_mono = time.monotonic()

        try:
            while max_frames <= 0 or yielded < max_frames:
                if min_proc_period_ns > 0 and last_proc_ns > 0:
                    elapsed_ns = time.monotonic_ns() - last_proc_ns
                    if elapsed_ns < min_proc_period_ns:
                        time.sleep((min_proc_period_ns - elapsed_ns) / 1e9)
                    frame_pkt = runner.slot.get_latest_nowait()
                    if frame_pkt is None or frame_pkt.seq <= last_seq:
                        frame_pkt = runner.slot.wait_next(last_seq, timeout_s=timeout_s)
                else:
                    frame_pkt = runner.slot.wait_next(last_seq, timeout_s=timeout_s)

                if frame_pkt is None:
                    if runner.slot.closed:
                        break  # end of file / synthetic source finished
                    stalled_s = time.monotonic() - last_frame_mono
                    if stall_timeout_s > 0 and stalled_s > stall_timeout_s:
                        logger.warning(
                            "No camera frames for %.1fs (camera.stall_timeout_s); stopping",
                            stalled_s,
                        )
                        break
                    continue  # network camera reconnecting or slow first frame

                last_frame_mono = time.monotonic()
                last_seq = frame_pkt.seq
                last_proc_ns = time.monotonic_ns()
                result = self.process_frame(frame_pkt, publish=True)
                yielded += 1
                yield frame_pkt, result
        finally:
            runner.stop()
            self._capture_runner = None
