# P-1 — Project Idea & Architecture Overview

> **Document purpose:** The single source of truth for *what* we are building and *how the system fits together*. It is written so that both humans and AI assistants (LLMs and coding agents) can read it as project context.
>
> **Status:** Draft v0.1 · Hackathon prototype phase
> **Track:** Health Hackathon — Hardware Track

---

## 0. TL;DR (for quick context loading)

- **Problem:** Some people with paralysis (e.g. ALS, locked-in syndrome, high spinal cord injury, severe stroke) cannot use a mouse, keyboard or touchscreen but **can still move their eyes**.
- **Solution:** A **low-cost, wearable eye-tracking system** that lets them control a computer with their eyes alone.
- **How it works:** A small **camera mounted on a spectacle frame** films one eye → the video goes to an **edge device** → **ML models** on the edge device estimate the **eye/gaze angle** → the angle is mapped to a **point on the monitor** → a **native desktop application** moves the cursor and performs **clicks and other basic actions**.
- **Deliverable type:** Hardware + **native desktop application**. It is **NOT a web app.**
- **Hardware is preliminary.** The specific camera, edge device and mounting may change after the prototype.

---

## 1. Problem Statement

| Aspect | Description |
|---|---|
| Target users | People with paralysis who keep voluntary eye movement but have little or no reliable control of their hands and limbs. |
| Core pain | Without a way to use a computer, they lose independent communication, internet access, entertainment and work. |
| Existing options | Commercial eye trackers and AAC (Augmentative & Alternative Communication) devices exist, but they are often **expensive**, **tied to one platform**, or **sensitive to head position and lighting**. |
| Our angle | A **cheap, head-mounted** tracker: the camera moves with the head, so the eye stays in a fixed position in the frame. Processing happens **locally on an edge device**, with no cloud, which keeps latency low and the video private. |

---

## 2. Solution Overview

The user wears glasses with a small camera pointed at one eye. The system continuously works out where the user is looking on the screen and turns that into computer input:

| User intent | Eye behaviour (proposed) | System action |
|---|---|---|
| Move pointer | Look at a point on the screen | Cursor moves to the gaze point (smoothed) |
| Left click | **Dwell**: keep looking at one spot for N ms *or* a deliberate long blink | Left click |
| Right click / double click / drag / scroll | Pick the action from an on-screen action bar, then dwell on the target | That action |
| Pause / resume tracking | Look at a dedicated on-screen "pause" zone, or a special blink pattern | Turns control on or off, so the user can read without clicking things |

> Exact gestures (dwell times, blink patterns) are **not final**. See §9, Open Decisions.

---

## 3. High-Level Architecture

```mermaid
flowchart LR
    subgraph WEAR["① Wearable (spectacles)"]
        CAM["Eye camera<br/>(+ optional IR LED)"]
    end

    subgraph EDGE["② Edge device"]
        CAP["Frame capture"]
        PRE["Pre-processing<br/>(crop, grayscale, normalize)"]
        ML["ML inference<br/>(eye/pupil detection +<br/>gaze-angle estimation)"]
        POST["Post-processing<br/>(filtering, blink detection)"]
    end

    subgraph HOST["③ Host computer + monitor"]
        APP["Native desktop application"]
        CAL["Calibration module<br/>(gaze angle → screen x,y)"]
        CTRL["Input controller<br/>(OS cursor & click API)"]
        UI["Overlay UI<br/>(cursor feedback, action bar)"]
    end

    CAM -- "video stream" --> CAP --> PRE --> ML --> POST
    POST -- "gaze angles + eye events" --> APP
    APP --> CAL --> CTRL
    APP --> UI
    CTRL -- "cursor move / click" --> MON[("Monitor")]
    UI --> MON
```

### Component layers

1. **Wearable (sensing layer):** the camera on the spectacles. Its only job is to capture a clear, steady image of the eye.
2. **Edge device (perception layer):** all the computer vision and ML work. It turns raw video into a small stream of **gaze angles and eye events**.
3. **Host application (interaction layer):** a native desktop app that turns gaze data into **screen coordinates** and **OS-level input** (cursor movement, clicks), and shows visual feedback to the user.

> **Architectural assumption (baseline):** The edge device and the host computer are **separate machines**. The edge device sends only lightweight gaze data, never video, to the host. A later variant could run the host app on the edge device itself, with the monitor attached directly to it. See §9.

---

## 4. End-to-End Data Flow

```
[Eye] → camera frame (raw image)
      → edge: capture @ target ≥30 FPS
      → edge: preprocess (ROI crop around eye, grayscale, contrast normalize, resize to model input)
      → edge: ML model → pupil center / eye landmarks → gaze angle (yaw θx, pitch θy)
      → edge: post-process (temporal smoothing, blink + fixation detection, confidence score)
      → transport: GazePacket (JSON or binary) over USB-serial / TCP / UDP / WebSocket
      → host app: apply per-user calibration mapping (θx, θy) → (screen_x, screen_y)
      → host app: interaction logic (dwell timer, blink → click, action-bar mode)
      → host app: OS input API → cursor moves / click fires
      → [Monitor] user sees result → adjusts gaze (closed feedback loop)
```

---

## 5. Component Details

### 5.1 Wearable hardware (preliminary, subject to change)

| Item | Current thinking | Notes |
|---|---|---|
| Frame | Ordinary spectacle frame (no lenses, or plain lenses) | Must be light and comfortable to wear for long periods. |
| Camera | Small USB or CSI camera module on an arm pointing at one eye | Close-up eye images. Fixed relative to the head. |
| Illumination | *(Optional)* Infrared (IR) LED with an IR-pass camera | IR makes the pupil stand out clearly and works in any room lighting. Must stay within eye-safety limits. |
| Connection to edge | Wired (USB/CSI) for the prototype | Wireless may be considered later. |

**Why head-mounted?** The camera moves with the head, so the eye's position in the image is stable. That makes pupil tracking simpler and more robust than a remote (desk-mounted) tracker. **Trade-off:** head movement relative to the screen changes the gaze-to-screen mapping, which calibration has to handle (see §5.3).

### 5.2 Edge device (perception layer)

- **Role:** Run the CV/ML pipeline in real time, close to the sensor.
- **Candidate hardware (TBD):** Raspberry Pi 5 / NVIDIA Jetson Nano or Orin Nano / similar SBC. A laptop can stand in during early development.
- **Pipeline stages:**
  1. **Capture:** read frames from the camera.
  2. **Pre-processing:** crop to the eye region of interest (ROI), convert to grayscale, normalize contrast and brightness, resize.
  3. **Eye / pupil detection:** find the pupil centre, plus optional eye landmarks or the iris contour.
  4. **Gaze estimation:** turn pupil position or eye features into **gaze angles** (horizontal yaw `θx` and vertical pitch `θy`).
  5. **Post-processing:**
     - Temporal smoothing (e.g. moving average, Kalman filter or One-Euro filter) to remove jitter.
     - **Blink detection** (eye-openness or eye aspect ratio).
     - **Fixation detection** (gaze held still within a small radius).
     - Confidence score for each frame.
- **Output:** a stream of `GazePacket` messages (see §6).
- **Possible model approaches (to be chosen):**
  - Classical CV baseline: thresholding + contour/ellipse fit for the pupil (fast, works well with IR).
  - Lightweight CNN for pupil/landmark segmentation or regression.
  - Gaze-regression model (eye image → angles).
  - Export to an edge-friendly format (TFLite / ONNX / TensorRT).

### 5.3 Host desktop application (interaction layer)

- **Type:** Native desktop app (**not a web app**). Framework is TBD, e.g. Python (PyQt / Tkinter), Electron, or C#/.NET.
- **Modules:**
  | Module | Responsibility |
  |---|---|
  | Connection manager | Receives `GazePacket`s from the edge device and handles disconnects and reconnects. |
  | Calibration | Shows N on-screen targets (e.g. a 5- or 9-point grid). Records the gaze angles at each one and fits a mapping `f(θx, θy) → (x, y)`, e.g. a polynomial or homography. Saves a profile per user. |
  | Interaction engine | Turns mapped gaze and events into intents: dwell-to-click, blink-to-click, mode switching, pause/resume. |
  | Input controller | Moves the real OS cursor and fires clicks through OS APIs (e.g. `pyautogui` / `pynput`, Win32 `SendInput`, macOS Quartz events). |
  | Overlay UI | Always-on-top overlay showing the gaze point, a dwell progress ring, an action bar (left / right / double click, drag, scroll) and connection status. |
  | Settings | Dwell time, smoothing strength, cursor speed and sensitivity, choice of click method, recalibration. |

---

## 6. Data Contracts (Interfaces)

### 6.1 `GazePacket` (edge device → host app)

Proposed schema. Field names are the reference for implementation.

```json
{
  "ts": 1733040000123,
  "seq": 1042,
  "theta_x": -4.82,
  "theta_y": 2.15,
  "pupil_px": [312.4, 228.9],
  "confidence": 0.93,
  "eye_open": true,
  "event": "none"
}
```

| Field | Type | Description |
|---|---|---|
| `ts` | int (ms, Unix epoch) | Timestamp when the frame was captured. |
| `seq` | int | Increasing frame or packet counter, used to detect dropped packets. |
| `theta_x` | float (degrees) | Horizontal gaze angle (yaw). Negative = left, positive = right. |
| `theta_y` | float (degrees) | Vertical gaze angle (pitch). Negative = down, positive = up. |
| `pupil_px` | [float, float] | Pupil centre in camera-image pixels (for debugging and calibration). |
| `confidence` | float 0–1 | How reliable the estimate is. The host should ignore or hold the cursor when this is low. |
| `eye_open` | bool | `false` while the eye is closed. |
| `event` | enum | `"none"`, `"blink"`, `"long_blink"`, `"double_blink"`, `"fixation_start"`, `"fixation_end"` |

### 6.2 Transport (TBD)

| Option | Pros | Cons |
|---|---|---|
| USB serial | Simple, no network needed | Needs a cable to the host |
| TCP / WebSocket over LAN | Easy to debug, cross-platform | Network setup and latency jitter |
| UDP | Lowest latency | No delivery guarantee (acceptable for streaming gaze) |

### 6.3 Calibration profile (stored on the host)

```json
{
  "user_id": "user_01",
  "created": "2026-12-01T10:00:00Z",
  "screen": { "width_px": 1920, "height_px": 1080 },
  "model": "poly2",
  "coefficients_x": [ ... ],
  "coefficients_y": [ ... ],
  "fit_error_px": 38.5
}
```

---

## 7. Non-Functional Requirements (targets)

| Requirement | Target (prototype) |
|---|---|
| End-to-end latency (eye moves → cursor moves) | < 100 ms |
| Frame rate on edge | ≥ 30 FPS |
| Pointing accuracy after calibration | Big enough to hit standard UI buttons (≈ 1–2° of visual angle) |
| Calibration time | < 1 minute |
| Privacy | Video never leaves the edge device. No cloud. |
| Comfort | Lightweight frame, usable for long sessions |
| Cost | Much cheaper than commercial eye trackers |
| Safety | Any IR illumination stays within eye-safety limits |

---

## 8. Scope

**In scope (hackathon MVP):**
- Spectacle-mounted camera prototype.
- Real-time pupil detection and gaze-angle estimation on the edge device.
- Calibration flow in the desktop app.
- Cursor movement plus at least **left click** (dwell or blink).
- Basic overlay feedback.

**Stretch goals:**
- Right click, double click, drag and scroll through an on-screen action bar.
- On-screen keyboard optimized for gaze typing.
- Head-movement compensation.
- Quick actions such as text-to-speech phrases or an emergency "call for help" button.

**Out of scope (for now):**
- Web app version.
- Cloud processing or storage.
- Medical-device certification.

---

## 9. Open Decisions / Assumptions

| # | Question | Current assumption |
|---|---|---|
| 1 | Final edge-device hardware? | TBD (Raspberry Pi 5 / Jetson class) |
| 2 | Visible-light or IR camera? | IR preferred for robustness, not yet final |
| 3 | Separate host PC, or edge device drives the monitor directly? | Separate host PC (baseline) |
| 4 | Transport protocol between edge and host? | TBD (see §6.2) |
| 5 | Desktop app framework / language? | TBD |
| 6 | Click method: dwell, blink, or both? | Both, selectable in settings |
| 7 | One eye or both eyes? | One eye for the MVP |
| 8 | ML approach: classical CV, CNN, or hybrid? | Classical CV baseline first, then ML for robustness |

---

## 10. Glossary

| Term | Meaning |
|---|---|
| **Edge device** | Small local computer (single-board computer) that runs ML next to the sensor instead of in the cloud. |
| **Gaze angle** | Direction the eye is pointing, given as horizontal (yaw) and vertical (pitch) angles. |
| **Calibration** | Per-user step that learns how gaze angles map to screen pixels. |
| **Dwell click** | A click triggered by keeping the gaze still on one spot for a set time. |
| **Fixation** | A period when the gaze stays within a small area. |
| **ROI** | Region of Interest: the cropped part of the image that contains the eye. |
| **AAC** | Augmentative & Alternative Communication: assistive tech for people who cannot speak or type. |
| **Midas touch problem** | The classic eye-tracking problem that looking at something can trigger it by accident. Dwell timers, pause zones and confirmation gestures address it. |

---

## 11. Notes for AI Assistants Consuming This File

- Treat this file as **project context**, not finished implementation detail. Anything marked **TBD** or listed in §9 is **undecided**. Do not assume a specific choice unless a later document states it.
- The product is a **native desktop application + hardware**. **Do not propose or generate a web app** unless explicitly asked.
- All video processing happens **locally on the edge device**. Do not introduce cloud dependencies.
- Use the `GazePacket` schema in §6.1 as the interface between the edge pipeline and the host app, unless a later document changes it.
- The target users have **severe motor impairment**. Interaction design must avoid accidental activation (the Midas touch problem) and must not require any hand input during normal use.
- Follow-up documents are expected to be named `P-2-*.md`, `P-3-*.md`, and so on.
