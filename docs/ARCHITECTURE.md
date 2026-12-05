# EyeTrack Technical Architecture

This document defines the software architecture for the real-time eye-tracking perception pipeline, complementing [P-1-Arch.md](../P-1-Arch.md).

## 1. Design Principles

1. **Zero-backlog low latency:** Capture runs on a dedicated thread draining V4L2 buffers (`CAP_PROP_BUFFERSIZE=1`) into a single-slot `LatestFrameSlot` that overwrites unread stale frames instead of queueing frame lag.
2. **Independent acquisition and processing rates & resolutions:**
   - `camera.width x camera.height` and `camera.acquisition_fps` govern capture independently of `processing.width x processing.height` and `processing.target_fps`.
   - When `processing.refine_on_full_res = true`, MediaPipe `FaceLandmarker` can run on a downscaled processing image (e.g., `320x240` on ARM Cortex-A53) while normalized coordinates map eye ROIs back to native camera resolution (`640x480`+) for sub-pixel pupil localization.
3. **Accuracy & occlusion safety first:**
   - Eye-socket gaze vectors are anchored to the rigid medial and lateral canthi (`33, 133` for subject right eye; `362, 263` for subject left eye), avoiding vertical eyelid-blink artifacts during squints.
   - `HeadPoseEstimator` uses warm-started `cv2.solvePnP` on 7 rigid facial landmarks (`1, 168, 33, 263, 61, 291, 152`) to compensate moderate head yaw/pitch/roll/translation.
   - `BlinkAndOcclusionDetector` tracks an adaptive open-eye EAR baseline with Schmitt-trigger hysteresis and cancels blink cycles on face/landmark loss so temporary occlusion never fires false assistive clicks.
4. **Dual perception modes:**
   - `binocular_mediapipe`: Hybrid MediaPipe `FaceLandmarker` + vectorized Timm & Barth gradient center + full-res dark-pupil ellipse/centroid refinement (`HybridPupilLocalizer`).
   - `wearable_monocular`: Pure classical CV dark-pupil ellipse tracker (`WearableMonocularEyeDetector`) for close-up monochrome/IR spectacle cameras where no full face is visible.

## 2. Pipeline Data Flow

```mermaid
flowchart LR
    CAM["CameraSource<br/>(Webcam V4L2/AVFoundation/DSHOW · ESP32 MJPEG · Video · Synthetic)"] --> THR["AsyncCaptureRunner<br/>(drains camera buffers, paces acq_fps)"]
    THR --> SLOT["LatestFrameSlot<br/>(1-slot drop-stale buffer)"]
    SLOT --> PREP["prepare_processing_frame<br/>(proc_res + native_gray)"]
    PREP -->|binocular_mediapipe| MP["MediaPipeFaceTracker<br/>(every landmark_interval frames)"]
    MP --> PUPIL["HybridPupilLocalizer<br/>(glint + Timm-Barth + dark core)"]
    MP --> HP["HeadPoseEstimator<br/>(warm-started solvePnP)"]
    PREP -->|wearable_monocular| MONO["WearableMonocularEyeDetector<br/>(hist percentiles + fitEllipse)"]
    PUPIL --> BLINK["BlinkAndOcclusionDetector<br/>(adaptive EAR + occlusion gate)"]
    MONO --> BLINK
    PUPIL --> GAZE["GazeEstimator<br/>(canthus UV + head comp + filter)"]
    MONO --> GAZE
    HP --> GAZE
    BLINK --> FIX["FixationDetector<br/>(I-DT dispersion)"]
    GAZE --> FIX
    FIX --> PKT["GazePacket (P-1 §6.1)"]
    PKT --> SINK["Transport Sinks<br/>(JSONL / UDP / TCP / Serial)"]
```

## 3. Coordinate & Sign Conventions

All perception stages operate on raw unmirrored camera images (`display.mirror_preview` only flips the rendered visualization frame):

- **Eye-socket normalized coordinates `(u, v)`:**
  - `u > 0`: pupil displaced toward the subject's **right** (toward outer corner `33` on right eye, inner corner `362` on left eye).
  - `v > 0`: pupil displaced **upward** toward the forehead, orthogonal to the inter-canthal axis (roll-invariant).
- **Gaze angles (`theta_x`, `theta_y` in degrees, matching `P-1-Arch.md` §6.1):**
  - `theta_x`: negative = left, positive = right.
  - `theta_y`: negative = down, positive = up.
- **3D Head Pose (`yaw_deg`, `pitch_deg`, `roll_deg`):**
  - `yaw_deg > 0`: subject turns head to their right.
  - `pitch_deg > 0`: subject tilts head upward.
  - `roll_deg > 0`: subject tilts left ear down / right ear up.

## 4. Target Hardware Deployment: Arduino UNO Q

The Arduino UNO Q integrates two distinct compute domains:

| Processor | Role | Responsibilities in EyeTrack |
|---|---|---|
| **Qualcomm Dragonwing QRB2210** (Quad-core ARM Cortex-A53, Debian Linux) | **Perception compute host** | Runs the entire `eyetrack` Python/OpenCV/TFLite pipeline (`configs/uno_q_ir_60fps.toml` or `configs/wearable_monocular.toml`). |
| **STM32U585 MCU** (Zephyr RTOS) | **Real-time peripheral / actuator bridge** | **No CV runs here.** Receives 36-byte CRC8 binary or JSONL `GazePacket` frames over UART/USB-CDC (`SerialGazeSink`) for assistive triggers, USB-HID output, or IR illumination safety PWM. |

### ARMv8 NEON Optimization Path

Hot inner loops (Timm & Barth gradient dot-product kernel) are isolated behind `VisionKernelBackend` in `src/eyetrack/accelerators/backend.py`. See `src/eyetrack/accelerators/neon_abi.md` for the C ABI (`eyetrack_timm_barth_f32`) to compile `libeyetrack_neon.so` with `-march=armv8-a+simd` for drop-in `ctypes` acceleration without modifying upstream pipeline modules.

## Camera Sources (cross-platform)

`eyetrack.capture.factory.build_camera_source()` picks the source from `camera.backend`
(`"auto"` infers it from `camera.source`):

| Source | Backend | Implementation |
|---|---|---|
| Webcam index `0` / `/dev/video0` | `native` (or `v4l2`, `avfoundation`, `dshow`, `msmf`, `any`) | `webcam.LocalCameraSource` — tries V4L2 on Linux, AVFoundation on macOS, DirectShow → Media Foundation on Windows, then `CAP_ANY`. A `v4l2` config on macOS/Windows falls back to that OS's API. |
| ESP32 address `192.168.4.1` / `esp32cam.local` | `esp32` | `network.MjpegHttpSource` on `http://<ip>:81/stream` |
| Any HTTP MJPEG URL | `mjpeg` | `network.MjpegHttpSource` — stdlib HTTP + `MjpegStreamParser` (Content-Length, falling back to JPEG SOI/EOI markers); decodes only the newest frame per read |
| JPEG snapshot URL (`/capture`, `*.jpg`) | `http_snapshot` | `network.HttpSnapshotSource`, polled at `camera.fps` |
| `rtsp://`, `udp://` … | `url` | `LocalCameraSource` via OpenCV FFMPEG |
| Video file / `synthetic` | `video` / `synthetic` | unchanged |

Network sources reconnect after WiFi drops or ESP32 reboots (`camera.reconnect`,
`camera.reconnect_delay_s`). The engine keeps waiting through reconnects and stops only if no
frame arrives for `camera.stall_timeout_s` (0 = never). `eyetrack.capture.fake_esp32` /
`scripts/fake_esp32_cam.py` imitate an ESP32-CAM for testing without hardware.
