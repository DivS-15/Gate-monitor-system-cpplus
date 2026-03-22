# Project Context

## Overview

This project is a backend service that ingests an RTSP video stream from a DVR camera (CP Plus) and performs real-time computer vision analysis to detect suspicious lingering activity at a defined gate area.

The primary goal is to identify a **person lingering within a predefined bounding region (gate ROI)** for more than a configured threshold (initially 10 seconds), and trigger an alert.

Current scope is intentionally narrow and iterative:

* Focus on **accurate person detection and bounding box tracking**
* Detect **lingering behavior (>= 10 seconds)**
* Filter detections to **male individuals only (temporary constraint)**
* Send **email alerts with captured image evidence**

Architecture:
RTSP Stream → Frame Capture (OpenCV) → Detection (YOLO / DNN) → ROI Filtering → Dwell Time Tracking → Alert Engine → Email Notification

---

## Tech Stack

* Language: **C++ (primary)**
* Computer Vision: **OpenCV (VideoCapture, DNN module)**
* Model: **YOLO (ONNX format preferred)**
* Email: **SMTP (libcurl) or HTTP email API (SendGrid/Mailgun)**
* Build: g++ / CMake
* Deployment Target: Local machine (Mac/Linux) initially, extensible to edge device

---

## Project Structure

```
/src
  main.cpp              # Entry point
  detector/             # Person detection + model inference
  tracking/             # Dwell/linger logic
  alert/                # Email + snapshot logic
  config/               # Config structs / loader

/models
  yolov8n.onnx          # Detection model

/output
  snapshots/            # Saved alert images

claude.md               # This file
```

---

## Local Setup (Mac)

### Dependencies (Homebrew)

* `opencv` (required)
* `cmake` (required)
* `onnxruntime` (optional, for better perf later)

### Build

```
g++ -std=c++17 src/main.cpp -o gate_monitor `pkg-config --cflags --libs opencv4`
```

Use CMake when splitting into multiple files.

### Run

```
./gate_monitor
```

### Notes

* Ensure RTSP stream is reachable before running
* Prefer using **substream (subtype=1)** for lower latency and CPU usage

---

## Architecture Decisions

### Inference: OpenCV DNN first, ONNX Runtime later

* Start with `cv::dnn::readNetFromONNX(...)` — fastest to get working
* Switch to ONNX Runtime if performance becomes an issue

### Performance Strategy

* Use RTSP **substream** (not main stream)
* Resize frames to **640x640** for model input
* Run inference every **3rd–5th frame**, not every frame
* Keep only class `person` from YOLO output
* Run gender classifier **selectively** (only after ~7–8s linger), not on every detection
* Move email/snapshot encoding to a **background thread**

### Implementation Stages

1. **Stage 1**: Person detection + ROI + 10s linger (no gender, no email)
2. **Stage 2**: Add male filter only when linger threshold is close
3. **Stage 3**: Add snapshot + email asynchronously

### Key Caveat

The harder problem is **male-only detection**, not person detection. Standard YOLO does not provide gender. This requires a secondary classifier and will add cost — run it selectively.

---

## Conventions

* Prefer **modular design**: detection, tracking, alerting should be isolated
* Avoid tight coupling between OpenCV capture and alert logic
* Use **chrono-based timing**, not frame count, for dwell detection
* Use **ROI intersection checks**, not full-frame triggers
* Always guard against:

  * empty frames
  * RTSP disconnects
  * false positives from single-frame detections

Naming:

* `detectPersons()` → detection
* `updateLingerState()` → tracking
* `sendAlert()` → alerting

---

## Core Logic Requirements

### 1. Person Detection + Bounding Box

* Detect humans using YOLO (class: person)
* Extract bounding boxes
* Filter detections that intersect with predefined **gate ROI**

### 2. Lingering Detection

* A person is considered "lingering" if:

  * Present inside ROI for **>= 10 seconds**
* Use:

  * `firstSeen` timestamp
  * `lastSeen` timestamp
* Allow small disappearance tolerance (2–3 seconds)

### 3. Gender Filtering (Temporary Constraint)

* Only trigger alerts if detected person is **male**

Note:

* Base YOLO models do NOT provide gender
* This requires:

  * secondary classifier (face-based or full-body gender model), OR
  * placeholder/mock filter initially

Treat this as:

* Pluggable module: `isMale(personCrop)`

---

## Alerting Requirements

### Trigger Condition

* Person is:

  * inside ROI
  * detected as male
  * lingering >= 10 seconds

### Action

* Capture current frame
* Save snapshot:

```
/output/snapshots/gate_<timestamp>.jpg
```

* Send email with:

  * Subject: "Gate Alert: Lingering person detected"
  * Body: includes timestamp and duration
  * Attachment: snapshot image

### Cooldown

* Prevent spam by enforcing cooldown (e.g., 5 minutes)

---

## Common Prompts

* "Focus on correctness before optimization"
* "Prefer time-based tracking over frame-based heuristics"
* "Assume RTSP streams can drop — always add retry logic"
* "Keep detection and alerting decoupled"
* "Design modules so gender filtering can be swapped later"

---

## Notes

* RTSP stream format (CP Plus):

```
rtsp://user:pass@ip:554/cam/realmonitor?channel=1&subtype=1
```

* Substream (`subtype=1`) is recommended for detection

* Main stream can be used for high-quality snapshot if needed

* This is an **edge-compute system** — optimize for:

  * low CPU usage
  * robustness
  * minimal latency

* Future improvements:

  * Replace naive linger logic with tracking (ByteTrack / DeepSORT)
  * Add multi-person tracking
  * Improve gender classification accuracy
  * Add video clip recording instead of single snapshot
  * Add dashboard / monitoring UI
