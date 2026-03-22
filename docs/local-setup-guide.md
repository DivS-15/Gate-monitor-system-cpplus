# Local Setup Guide — Gate Monitor (Mac)

## How to run locally

### Option A: Fastest path for MVP

* **OpenCV + ONNX** (via `cv::dnn::readNetFromONNX`)
* Small model: **YOLOv8 nano** (`yolov8n.onnx`)
* RTSP **substream**
* Inference every **3rd–5th frame**

### Local flow

RTSP stream from DVR → decode frame (OpenCV) → resize to 640x640 → run YOLO ONNX inference → keep only `person` detections → check bbox intersects gate ROI → track dwell time → if dwell >= 10s and male filter passes → save image + send email

---

## Mac dependencies

```bash
brew install opencv cmake
# optional, for better inference performance later:
brew install onnxruntime
```

---

## Project structure

```text
gate-monitor/
  CMakeLists.txt
  src/
    main.cpp
    detector.cpp / detector.h
    tracker.cpp  / tracker.h
    alert.cpp    / alert.h
  models/
    yolo.onnx
  output/
    snapshots/
```

---

## Minimal C++ skeleton

```cpp
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <iostream>

int main() {
    std::string rtsp =
        "rtsp://admin:YOUR_ENCODED_PASSWORD@192.168.29.218:554/cam/realmonitor?channel=1&subtype=1";
    std::string modelPath = "models/yolo.onnx";

    cv::VideoCapture cap(rtsp, cv::CAP_FFMPEG);
    if (!cap.isOpened()) {
        std::cerr << "Failed to open RTSP stream\n";
        return 1;
    }

    cv::dnn::Net net = cv::dnn::readNetFromONNX(modelPath);

    cv::Mat frame;
    while (cap.read(frame)) {
        if (frame.empty()) continue;

        cv::Mat blob = cv::dnn::blobFromImage(
            frame,
            1.0 / 255.0,
            cv::Size(640, 640),
            cv::Scalar(),
            true,
            false
        );

        net.setInput(blob);
        std::vector<cv::Mat> outputs;
        net.forward(outputs, net.getUnconnectedOutLayersNames());

        // Parse YOLO output here
        // Filter for class == person
        // Draw boxes or print detections

        cv::imshow("RTSP", frame);
        if (cv::waitKey(1) == 27) break;
    }

    return 0;
}
```

---

## Build

```bash
# Single file
g++ -std=c++17 src/main.cpp -o gate_monitor `pkg-config --cflags --libs opencv4`

# Multi-file: use CMake
```

---

## Performance considerations

### What makes it slow

* Using **main stream** instead of substream
* Running inference on **every frame**
* Using a larger model (e.g., YOLOv8 large)
* Running gender classification on every detection
* Synchronous email/image encoding in the hot loop

### What keeps it light

* Use `subtype=1` (substream)
* Resize frames to `640x640`
* Run detection every 3rd–5th frame
* Keep only class `person`
* Run gender classifier only after linger timer reaches ~7–8s
* Move email sending to a background thread

### Practical answer

For **one DVR stream**, a **small YOLO ONNX model**, **substream**, and inference at **2–5 FPS**, most modern Macs handle it fine for an MVP.

---

## Implementation stages

### Stage 1
Person detection + ROI + 10s linger timer.
No gender check, no email.

### Stage 2
Add male filter only when a person has already lingered ~7–8 seconds.

### Stage 3
Add snapshot + email asynchronously.

---

## Inference engine options

| Engine | Pros | Cons |
|--------|------|------|
| OpenCV DNN | Zero extra deps, loads ONNX directly | Slower than dedicated runtime |
| ONNX Runtime | Faster, cross-platform accelerator | Extra dependency |

**Recommendation**: Start with OpenCV DNN. Switch to ONNX Runtime if perf is insufficient.

---

## Key caveat: Gender detection

Standard YOLO detects people, not gender. Male-only filtering requires a **secondary classifier** (face-based or full-body gender model). This adds inference cost — run it selectively, not on every frame/detection.

Implement as pluggable module: `isMale(personCrop)` with a mock/placeholder initially.
