"""Core data structures and wire contracts aligned with P-1-Arch.md."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import struct
from typing import Any, Literal

import numpy as np

GazeEvent = Literal[
    "none",
    "blink",
    "long_blink",
    "double_blink",
    "fixation_start",
    "fixation_end",
]

EyeSide = Literal["left", "right", "monocular"]


@dataclass(slots=True)
class FramePacket:
    """Captured video frame with dual timestamps for latency and monotonic ordering."""

    seq: int
    captured_epoch_ms: int
    captured_mono_ns: int
    image: np.ndarray
    is_monochrome: bool = False
    source_fps: float = 0.0

    @property
    def height(self) -> int:
        return int(self.image.shape[0])

    @property
    def width(self) -> int:
        return int(self.image.shape[1])


@dataclass(slots=True)
class EyeObservation:
    """Per-eye detection, sub-pixel pupil localization, and reliability metadata."""

    eye_id: EyeSide
    detected: bool
    pupil_px: tuple[float, float] = (0.0, 0.0)
    iris_center_px: tuple[float, float] = (0.0, 0.0)
    iris_radius_px: float = 0.0
    pupil_radius_px: float = 0.0
    inner_corner_px: tuple[float, float] = (0.0, 0.0)
    outer_corner_px: tuple[float, float] = (0.0, 0.0)
    contour_px: np.ndarray | None = None
    ear: float = 0.0
    blink_blendshape: float | None = None
    confidence: float = 0.0
    occluded: bool = False
    roi_bbox: tuple[int, int, int, int] | None = None
    method: str = "none"


@dataclass(slots=True)
class HeadPose:
    """3D head pose relative to the camera frame."""

    valid: bool
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    tvec_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rvec: tuple[float, float, float] = (0.0, 0.0, 0.0)
    reprojection_error_px: float = 0.0
    confidence: float = 0.0


@dataclass(slots=True)
class GazeEstimate:
    """Relative eye-in-head and head-compensated gaze angles."""

    theta_x: float = 0.0
    theta_y: float = 0.0
    raw_theta_x: float = 0.0
    raw_theta_y: float = 0.0
    eye_yaw_deg: float = 0.0
    eye_pitch_deg: float = 0.0
    normalized_uv: tuple[float, float] = (0.0, 0.0)
    pupil_px: tuple[float, float] = (0.0, 0.0)
    confidence: float = 0.0
    screen_px: tuple[float, float] | None = None


# Binary frame format for low-overhead UART/UDP streaming (little-endian, 33 bytes):
# magic(2s='GP'), version(B=1), ts(Q), seq(I), theta_x(f), theta_y(f),
# pupil_x(f), pupil_y(f), confidence(f), flags(B: bit0=eye_open), event_code(B), crc8(B)
_BINARY_STRUCT = struct.Struct("<2sBQIfffffBBB")
_EVENT_TO_CODE: dict[str, int] = {
    "none": 0,
    "blink": 1,
    "long_blink": 2,
    "double_blink": 3,
    "fixation_start": 4,
    "fixation_end": 5,
}
_CODE_TO_EVENT: dict[int, GazeEvent] = {v: k for k, v in _EVENT_TO_CODE.items()}  # type: ignore[misc]


def _crc8(data: bytes) -> int:
    crc = 0
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 0x80:
                crc = ((crc << 1) ^ 0x07) & 0xFF
            else:
                crc = (crc << 1) & 0xFF
    return crc


@dataclass(slots=True)
class GazePacket:
    """Wire contract between edge perception pipeline and host/MCU consumer (P-1 §6.1)."""

    ts: int
    seq: int
    theta_x: float
    theta_y: float
    pupil_px: tuple[float, float]
    confidence: float
    eye_open: bool
    event: GazeEvent = "none"

    def to_dict(self) -> dict[str, Any]:
        return {
            "ts": int(self.ts),
            "seq": int(self.seq),
            "theta_x": round(float(self.theta_x), 3),
            "theta_y": round(float(self.theta_y), 3),
            "pupil_px": [round(float(self.pupil_px[0]), 2), round(float(self.pupil_px[1]), 2)],
            "confidence": round(float(self.confidence), 3),
            "eye_open": bool(self.eye_open),
            "event": self.event,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), separators=(",", ":"))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GazePacket:
        pupil = data["pupil_px"]
        return cls(
            ts=int(data["ts"]),
            seq=int(data["seq"]),
            theta_x=float(data["theta_x"]),
            theta_y=float(data["theta_y"]),
            pupil_px=(float(pupil[0]), float(pupil[1])),
            confidence=float(data["confidence"]),
            eye_open=bool(data["eye_open"]),
            event=data.get("event", "none"),
        )

    def to_binary(self) -> bytes:
        """Encode compact 36-byte CRC8-protected binary packet for UART/STM32 Zephyr."""
        flags = 0x01 if self.eye_open else 0x00
        event_code = _EVENT_TO_CODE.get(self.event, 0)
        body = _BINARY_STRUCT.pack(
            b"GP",
            1,
            int(self.ts),
            int(self.seq),
            float(self.theta_x),
            float(self.theta_y),
            float(self.pupil_px[0]),
            float(self.pupil_px[1]),
            float(self.confidence),
            flags,
            event_code,
            0,
        )
        crc = _crc8(body[:-1])
        return body[:-1] + bytes((crc,))

    @classmethod
    def from_binary(cls, payload: bytes) -> GazePacket:
        if len(payload) != _BINARY_STRUCT.size:
            raise ValueError(f"Expected {_BINARY_STRUCT.size} bytes, got {len(payload)}")
        if _crc8(payload[:-1]) != payload[-1]:
            raise ValueError("CRC8 mismatch in binary GazePacket")
        magic, version, ts, seq, tx, ty, px, py, conf, flags, event_code, _ = (
            _BINARY_STRUCT.unpack(payload)
        )
        if magic != b"GP" or version != 1:
            raise ValueError(f"Invalid header magic={magic!r}, version={version}")
        return cls(
            ts=ts,
            seq=seq,
            theta_x=tx,
            theta_y=ty,
            pupil_px=(px, py),
            confidence=conf,
            eye_open=bool(flags & 0x01),
            event=_CODE_TO_EVENT.get(event_code, "none"),
        )


@dataclass(slots=True)
class CalibrationProfile:
    """User calibration mapping gaze angles to screen pixels (P-1 §6.3)."""

    user_id: str
    created: str
    screen: dict[str, int]
    model: str
    coefficients_x: list[float]
    coefficients_y: list[float]
    fit_error_px: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CalibrationProfile:
        return cls(
            user_id=str(data["user_id"]),
            created=str(data["created"]),
            screen={
                "width_px": int(data["screen"]["width_px"]),
                "height_px": int(data["screen"]["height_px"]),
            },
            model=str(data["model"]),
            coefficients_x=[float(v) for v in data["coefficients_x"]],
            coefficients_y=[float(v) for v in data["coefficients_y"]],
            fit_error_px=float(data["fit_error_px"]),
        )


@dataclass(slots=True)
class TrackingResult:
    """Rich internal pipeline output combining GazePacket with diagnostics."""

    packet: GazePacket
    gaze: GazeEstimate
    head_pose: HeadPose | None = None
    left_eye: EyeObservation | None = None
    right_eye: EyeObservation | None = None
    monocular_eye: EyeObservation | None = None
    ear: float = 0.0
    occluded: bool = False
    fixating: bool = False
    capture_fps: float = 0.0
    processing_fps: float = 0.0
    latency_ms: float = 0.0
    stage_timings_ms: dict[str, float] = field(default_factory=dict)
