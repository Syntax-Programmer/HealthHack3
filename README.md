# HealthHack3 — Lightweight Real-Time Eye Tracking System

Modular, low-latency, hardware-portable eye-tracking perception system designed for both desktop Linux webcams and future embedded Linux deployment (Arduino UNO Q / Qualcomm QRB2210). Built to implement the perception and data-contract architecture defined in [P-1-Arch.md](P-1-Arch.md).

## Key Capabilities

- **Binocular & Monocular Modes:**
  - `binocular_mediapipe`: MediaPipe Tasks `FaceLandmarker` (478 facial/iris landmarks) fused with vectorized Timm & Barth radial-gradient localization and full-resolution dark-pupil ellipse/centroid refinement (`HybridPupilLocalizer`).
  - `wearable_monocular`: Pure classical OpenCV/NumPy dark-pupil ellipse tracker (`WearableMonocularEyeDetector`) for close-up monochrome/IR spectacle cameras without full-face framing.
- **Head-Movement Stability:** Canthus-anchored `(u, v)` eye-socket normalization (scale-, translation-, and roll-invariant) combined with warm-started 7-point `cv2.solvePnP` 3D head pose compensation (`HeadPoseEstimator`).
- **Blink, Event & Occlusion Handling:** Adaptive baseline EAR Schmitt trigger detecting `blink`, `long_blink`, and `double_blink` plus dispersion-threshold `fixation_start`/`fixation_end` and occlusion gating (prevents false triggers when the face/eye is occluded).
- **Decoupled Low-Latency Pipeline:** Dedicated capture thread draining V4L2 buffers into a 1-slot drop-stale `LatestFrameSlot`, with independently configurable camera capture resolution/FPS and processing resolution/FPS.
- **Pluggable Filtering & Calibration:** One-Euro (default), Constant-Velocity Kalman, and EMA temporal filters; ridge-regularized `poly1`/`poly2` 5- or 9-point screen calibration matching [P-1-Arch.md](P-1-Arch.md) §6.3.
- **Transport Sinks:** JSONL (stdout/file), UDP, non-blocking TCP server, and UART/USB-Serial (JSONL or 36-byte CRC8 binary framing for UNO Q ↔ STM32U585 Zephyr) emitting `GazePacket` per [P-1-Arch.md](P-1-Arch.md) §6.1.

## Repository Structure

```text
├── configs/
│   ├── default_webcam.toml       # /dev/video0 640x480 MJPG laptop webcam config
│   ├── uno_q_ir_60fps.toml       # UNO Q QRB2210 60-120 FPS IR/mono config
│   └── wearable_monocular.toml   # Close-up spectacle camera classical-CV config
├── docs/
│   └── ARCHITECTURE.md           # Pipeline, coordinate conventions, UNO Q & NEON ABI
├── models/
│   └── face_landmarker.task      # MediaPipe FaceLandmarker bundle
├── scripts/
│   ├── run_tracker.py            # Live tracking launcher
│   ├── benchmark_camera.py       # Capture & per-stage CV latency benchmark
│   ├── calibrate_screen.py       # 5/9-point screen calibration tool
│   └── udp_receiver.py           # Minimal host-side UDP GazePacket listener
├── src/eyetrack/
│   ├── capture/                  # CameraSource, V4L2/MJPG reader, LatestFrameSlot, SyntheticEyeSource
│   ├── vision/                   # Preprocess, MediaPipe wrapper, HybridPupilLocalizer, Wearable, HeadPose
│   ├── gaze/                     # GazeEstimator, OneEuro/Kalman/EMA filters, Blink/Fixation, Calibration
│   ├── transport/                # JSONL, UDP, TCP, Serial sinks
│   ├── pipeline/                 # EyeTrackingEngine, RollingMetrics
│   ├── ui/                       # Diagnostic HUD overlay & interactive calibration UI
│   └── accelerators/             # NumPy & optional C/ARMv8 NEON ctypes kernel backend
└── tests/                        # Unit & end-to-end tests
```

## Quick Start

Activate the project virtual environment (or any Python >= 3.11 environment with `opencv-python`, `mediapipe`, `numpy`):

```bash
source Modules/Camera/.venv/bin/activate
```

### 1. Run Live Tracking (`/dev/video0`)

```bash
PYTHONPATH=src python -m eyetrack run --config configs/default_webcam.toml --preview
# Or via helper script:
python scripts/run_tracker.py --config configs/default_webcam.toml --preview --udp 127.0.0.1:5555
```

Controls inside the preview window:
- `r`: Recenter neutral gaze offset (`u0, v0`) while looking straight at the screen center.
- `q` / `Esc`: Quit and print pipeline metrics summary.

### 2. Run 9-Point Screen Calibration

```bash
python scripts/calibrate_screen.py --config configs/default_webcam.toml --points 9 --out profiles/user_01.json
# Then run with calibration active:
python scripts/run_tracker.py --config configs/default_webcam.toml --preview --calibration profiles/user_01.json
```

### 3. Benchmark Camera & Pipeline Latency

```bash
# Measure raw hardware acquisition throughput on /dev/video0:
python scripts/benchmark_camera.py --config configs/default_webcam.toml --capture-only --frames 150

# Measure end-to-end CV pipeline latency:
python scripts/benchmark_camera.py --config configs/default_webcam.toml --frames 150

# Offline synthetic benchmark (no camera required):
python scripts/benchmark_camera.py --config configs/wearable_monocular.toml --synthetic --frames 150
```

### 4. Run Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```
