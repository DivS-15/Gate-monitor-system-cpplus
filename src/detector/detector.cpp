#include "detector/detector.h"
#include <iostream>

static constexpr int PERSON_CLASS_ID = 0; // COCO class 0 = person

bool Detector::init(const std::string& modelPath, int inputWidth, int inputHeight,
                    float confThreshold, float nmsThreshold, float minAspectRatio) {
    inputWidth_ = inputWidth;
    inputHeight_ = inputHeight;
    confThreshold_ = confThreshold;
    nmsThreshold_ = nmsThreshold;
    minAspectRatio_ = minAspectRatio;

    net_ = cv::dnn::readNetFromONNX(modelPath);
    if (net_.empty()) {
        std::cerr << "[Detector] Failed to load model: " << modelPath << "\n";
        return false;
    }

    // Prefer CPU backend for portability; switch to CUDA if available
    net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);

    std::cout << "[Detector] Model loaded: " << modelPath << "\n";
    return true;
}

std::vector<Detection> Detector::detectPersons(const cv::Mat& frame) {
    cv::Mat blob = cv::dnn::blobFromImage(
        frame,
        1.0 / 255.0,
        cv::Size(inputWidth_, inputHeight_),
        cv::Scalar(),
        true,  // swapRB
        false  // crop
    );

    net_.setInput(blob);
    std::vector<cv::Mat> outputs;
    net_.forward(outputs, net_.getUnconnectedOutLayersNames());

    return parseYoloOutput(outputs, frame.cols, frame.rows);
}

std::vector<Detection> Detector::parseYoloOutput(const std::vector<cv::Mat>& outputs,
                                                  int frameWidth, int frameHeight) {
    // YOLOv8 output shape: [1, 84, 8400] (transposed from older YOLO formats)
    // 84 = 4 bbox coords + 80 class scores
    // 8400 = number of detections

    std::vector<int> classIds;
    std::vector<float> confidences;
    std::vector<cv::Rect> boxes;

    const cv::Mat& output = outputs[0];

    // YOLOv8 output is [1, 84, N] — we need to transpose to [N, 84]
    int rows = output.size[2]; // number of detections
    int cols = output.size[1]; // 4 + num_classes

    cv::Mat det;
    // Reshape to 2D [84, N] then transpose to [N, 84]
    cv::Mat reshaped = output.reshape(1, cols);
    cv::transpose(reshaped, det);

    float xScale = static_cast<float>(frameWidth) / inputWidth_;
    float yScale = static_cast<float>(frameHeight) / inputHeight_;

    for (int i = 0; i < rows; i++) {
        const float* row = det.ptr<float>(i);

        // First 4 values: cx, cy, w, h
        float cx = row[0];
        float cy = row[1];
        float w = row[2];
        float h = row[3];

        // Remaining values: class scores
        const float* classScores = row + 4;
        int numClasses = cols - 4;

        // Find best class
        int bestClassId = 0;
        float bestScore = classScores[0];
        for (int c = 1; c < numClasses; c++) {
            if (classScores[c] > bestScore) {
                bestScore = classScores[c];
                bestClassId = c;
            }
        }

        if (bestScore < confThreshold_) continue;
        if (bestClassId != PERSON_CLASS_ID) continue;

        // Convert from center-format to top-left corner
        int x = static_cast<int>((cx - w / 2.0f) * xScale);
        int y = static_cast<int>((cy - h / 2.0f) * yScale);
        int bw = static_cast<int>(w * xScale);
        int bh = static_cast<int>(h * yScale);

        // Clamp to frame boundaries
        x = std::max(0, x);
        y = std::max(0, y);
        bw = std::min(bw, frameWidth - x);
        bh = std::min(bh, frameHeight - y);

        boxes.push_back(cv::Rect(x, y, bw, bh));
        confidences.push_back(bestScore);
        classIds.push_back(bestClassId);
    }

    // Non-maximum suppression
    std::vector<int> indices;
    cv::dnn::NMSBoxes(boxes, confidences, confThreshold_, nmsThreshold_, indices);

    std::vector<Detection> results;
    for (int idx : indices) {
        const auto& box = boxes[idx];
        // Filter out non-person shapes (bikes, vehicles) by aspect ratio
        // Persons are taller than wide, so height/width should exceed threshold
        if (box.width > 0 && static_cast<float>(box.height) / box.width < minAspectRatio_) {
            continue;
        }
        results.push_back({box, confidences[idx], classIds[idx]});
    }

    return results;
}
