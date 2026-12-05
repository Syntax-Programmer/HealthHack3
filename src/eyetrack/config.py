"""Strongly-typed configuration schema with TOML, JSON, and optional YAML loaders."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import tomllib
from typing import Any, Literal


CAMERA_BACKENDS = (
    "auto",           # infer from `source` (index -> webcam, IP/URL -> network camera, path -> video)
    "native",         # local webcam via this OS's best API (V4L2 / AVFoundation / DSHOW+MSMF)
    "v4l2",           # Linux V4L2 (falls back to the native API on macOS/Windows)
    "avfoundation",   # macOS
    "dshow",          # Windows DirectShow
    "msmf",           # Windows Media Foundation
    "any",            # let OpenCV choose
    "esp32",          # ESP32-CAM: `source` is an IP/host or URL; streams http://<ip>:81/stream
    "mjpeg",          # any HTTP multipart MJPEG stream URL
    "http_snapshot",  # poll a single-JPEG URL (ESP32 /capture) at `fps`
    "url",            # RTSP / other network stream opened by OpenCV FFMPEG
    "video",          # video file
    "synthetic",      # built-in synthetic eye generator
)


@dataclass(slots=True)
class CameraConfig:
    source: int | str = 0
    backend: str = "auto"
    pixel_format: str = "MJPG"
    width: int = 640
    height: int = 480
    fps: float = 30.0
    acquisition_fps: float = 0.0
    buffer_size: int = 1
    flip_horizontal: bool = False
    flip_vertical: bool = False
    rotate_deg: int = 0
    monochrome: bool = False
    # Network cameras (ESP32 / MJPEG / snapshot / RTSP)
    network_timeout_s: float = 5.0
    reconnect: bool = True
    reconnect_delay_s: float = 1.0
    # Stop the run if no frame arrives for this long (0 = wait forever)
    stall_timeout_s: float = 10.0


@dataclass(slots=True)
class ProcessingConfig:
    mode: Literal["binocular_mediapipe", "wearable_monocular"] = "binocular_mediapipe"
    width: int = 640
    height: int = 480
    target_fps: float = 0.0
    refine_on_full_res: bool = True
    landmark_interval: int = 1
    model_path: str = "models/face_landmarker.task"
    min_face_detection_confidence: float = 0.5
    min_face_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    use_blendshapes: bool = False
    delegate: Literal["cpu", "gpu"] = "cpu"
    pupil_backend: Literal["hybrid", "mediapipe_only", "classical_only"] = "hybrid"
    pupil_roi_width: int = 40
    glint_suppression: bool = True
    clahe_clip_limit: float = 2.0
    kernel_accelerator: Literal["auto", "numpy", "neon_c"] = "auto"


@dataclass(slots=True)
class GazeConfig:
    head_pose_compensation: bool = True
    head_comp_gain_x: float = 1.0
    head_comp_gain_y: float = 1.0
    eyeball_radius_mm: float = 12.5
    inter_canthal_width_mm: float = 30.0
    neutral_offset_u: float = 0.0
    neutral_offset_v: float = 0.04
    filter_type: Literal["one_euro", "ema", "kalman", "none"] = "one_euro"
    one_euro_min_cutoff: float = 1.2
    one_euro_beta: float = 0.04
    one_euro_d_cutoff: float = 1.0
    ema_alpha: float = 0.35
    kalman_process_noise: float = 0.05
    kalman_measurement_noise: float = 0.35
    calibration_profile_path: str | None = None


@dataclass(slots=True)
class EventsConfig:
    ear_close_ratio: float = 0.62
    ear_open_ratio: float = 0.76
    ear_abs_close: float = 0.17
    ear_abs_open: float = 0.21
    min_blink_ms: float = 55.0
    long_blink_ms: float = 550.0
    double_blink_window_ms: float = 450.0
    occlusion_confidence_threshold: float = 0.25
    occlusion_hold_frames: int = 3
    fixation_dispersion_deg: float = 1.8
    fixation_min_duration_ms: float = 160.0


@dataclass(slots=True)
class TransportConfig:
    stdout_jsonl: bool = False
    jsonl_path: str | None = None
    udp_host: str | None = None
    udp_port: int = 5555
    tcp_host: str | None = None
    tcp_port: int = 5556
    serial_port: str | None = None
    serial_baud: int = 115200
    serial_binary: bool = False


@dataclass(slots=True)
class DisplayConfig:
    show_preview: bool = False
    mirror_preview: bool = True
    window_name: str = "EyeTrack Monitor"
    show_landmarks: bool = True
    show_pupil_roi: bool = False
    show_gaze_vector: bool = True
    show_metrics: bool = True


@dataclass(slots=True)
class TrackerConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    processing: ProcessingConfig = field(default_factory=ProcessingConfig)
    gaze: GazeConfig = field(default_factory=GazeConfig)
    events: EventsConfig = field(default_factory=EventsConfig)
    transport: TransportConfig = field(default_factory=TransportConfig)
    display: DisplayConfig = field(default_factory=DisplayConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _merge_dataclass(instance: Any, updates: dict[str, Any]) -> None:
    valid_fields = {f for f in instance.__dataclass_fields__}
    unknown = set(updates.keys()) - valid_fields
    if unknown:
        raise ValueError(f"Unknown configuration keys for {type(instance).__name__}: {sorted(unknown)}")
    for key, val in updates.items():
        setattr(instance, key, val)


def config_from_dict(raw: dict[str, Any]) -> TrackerConfig:
    cfg = TrackerConfig()
    section_map = {
        "camera": cfg.camera,
        "processing": cfg.processing,
        "gaze": cfg.gaze,
        "events": cfg.events,
        "transport": cfg.transport,
        "display": cfg.display,
    }
    unknown_sections = set(raw.keys()) - set(section_map.keys())
    if unknown_sections:
        raise ValueError(f"Unknown configuration sections: {sorted(unknown_sections)}")
    for section_name, section_obj in section_map.items():
        if section_name in raw:
            if not isinstance(raw[section_name], dict):
                raise ValueError(f"Section '{section_name}' must be a mapping")
            _merge_dataclass(section_obj, raw[section_name])
    validate_config(cfg)
    return cfg


def validate_config(cfg: TrackerConfig) -> None:
    if cfg.camera.backend not in CAMERA_BACKENDS:
        raise ValueError(
            f"camera.backend must be one of {list(CAMERA_BACKENDS)}, got {cfg.camera.backend!r}"
        )
    if cfg.camera.network_timeout_s <= 0:
        raise ValueError("camera.network_timeout_s must be > 0")
    if cfg.camera.reconnect_delay_s < 0 or cfg.camera.stall_timeout_s < 0:
        raise ValueError("camera.reconnect_delay_s and camera.stall_timeout_s must be >= 0")
    if cfg.camera.width <= 0 or cfg.camera.height <= 0:
        raise ValueError("Camera resolution must be positive")
    if cfg.camera.rotate_deg not in (0, 90, 180, 270):
        raise ValueError("camera.rotate_deg must be one of 0, 90, 180, 270")
    if cfg.processing.width < 0 or cfg.processing.height < 0:
        raise ValueError("Processing dimensions must be >= 0")
    if cfg.processing.landmark_interval < 1:
        raise ValueError("processing.landmark_interval must be >= 1")
    if cfg.processing.pupil_roi_width < 12:
        raise ValueError("processing.pupil_roi_width must be >= 12")
    if cfg.events.ear_close_ratio >= cfg.events.ear_open_ratio:
        raise ValueError("events.ear_close_ratio must be < events.ear_open_ratio")
    if cfg.events.min_blink_ms >= cfg.events.long_blink_ms:
        raise ValueError("events.min_blink_ms must be < events.long_blink_ms")


def load_config(path: str | Path) -> TrackerConfig:
    """Load TrackerConfig from a .toml, .json, or (if PyYAML installed) .yaml/.yml file."""
    cfg_path = Path(path)
    suffix = cfg_path.suffix.lower()
    raw_text = cfg_path.read_text(encoding="utf-8")
    if suffix == ".toml":
        data = tomllib.loads(raw_text)
    elif suffix == ".json":
        data = json.loads(raw_text)
    elif suffix in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError(
                "PyYAML is required to load .yaml/.yml configs; use .toml or .json, "
                "or install pyyaml."
            ) from exc
        data = yaml.safe_load(raw_text) or {}
    else:
        raise ValueError(f"Unsupported config extension '{suffix}'. Expected .toml, .json, or .yaml")
    return config_from_dict(data)
