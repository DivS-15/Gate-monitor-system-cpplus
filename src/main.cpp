#include <opencv2/opencv.hpp>
#include <iostream>
#include <chrono>
#include <thread>

#include "config/config.h"
#include "detector/detector.h"
#include "tracking/tracker.h"
#include "alert/alert.h"

static bool bboxInsidePolygon(const cv::Rect& bbox, const std::vector<cv::Point>& polygon) {
    // Check if the center-bottom of the bbox (feet position) is inside the polygon
    cv::Point center(bbox.x + bbox.width / 2, bbox.y + bbox.height);
    return cv::pointPolygonTest(polygon, cv::Point2f(center), false) >= 0;
}

static std::vector<Detection> filterByROI(const std::vector<Detection>& detections,
                                          const std::vector<cv::Point>& roiPoly) {
    std::vector<Detection> result;
    for (const auto& det : detections) {
        if (bboxInsidePolygon(det.bbox, roiPoly)) {
            result.push_back(det);
        }
    }
    return result;
}

int main() {
    Config cfg;

    // --- Initialize detector ---
    Detector detector;
    if (!detector.init(cfg.modelPath, cfg.inputWidth, cfg.inputHeight,
                       cfg.confidenceThreshold, cfg.nmsThreshold, cfg.minAspectRatio)) {
        std::cerr << "Failed to initialize detector\n";
        return 1;
    }

    // --- Initialize tracker and alert engine ---
    Tracker tracker(cfg.lingerThresholdSec, cfg.disappearanceToleranceSec);
    AlertEngine alertEngine(cfg.snapshotDir, cfg.alertCooldownSec);

    // --- Open RTSP stream ---
    std::cout << "[Main] Connecting to RTSP stream...\n";
    cv::VideoCapture cap;
    cap.set(cv::CAP_PROP_BUFFERSIZE, 1);
    if (!cap.open(cfg.rtspUrl, cv::CAP_FFMPEG)) {
        std::cerr << "[Main] Failed to open RTSP stream: " << cfg.rtspUrl << "\n";
        return 1;
    }
    std::cout << "[Main] Stream opened successfully\n";

    int frameWidth = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    int frameHeight = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    auto roiPoly = cfg.getAbsoluteROI(frameWidth, frameHeight);
    std::cout << "[Main] Frame: " << frameWidth << "x" << frameHeight << "\n";

    cv::Mat frame;
    int frameCount = 0;
    int consecutiveFailures = 0;
    constexpr int MAX_FAILURES = 30;

    while (true) {
        if (!cap.read(frame) || frame.empty()) {
            consecutiveFailures++;
            std::cerr << "[Main] Empty frame (" << consecutiveFailures << "/" << MAX_FAILURES << ")\n";
            if (consecutiveFailures >= MAX_FAILURES) {
                std::cerr << "[Main] Too many failures, attempting reconnect...\n";
                cap.release();
                std::this_thread::sleep_for(std::chrono::seconds(2));
                if (!cap.open(cfg.rtspUrl, cv::CAP_FFMPEG)) {
                    std::cerr << "[Main] Reconnect failed\n";
                    return 1;
                }
                consecutiveFailures = 0;
                std::cout << "[Main] Reconnected\n";
            }
            continue;
        }
        consecutiveFailures = 0;
        frameCount++;

        // Run inference every Nth frame
        if (frameCount % cfg.inferenceInterval != 0) continue;

        // Detect persons
        auto detections = detector.detectPersons(frame);

        // Filter to ROI
        auto roiDetections = filterByROI(detections, roiPoly);

        // Update linger tracking
        auto lingerers = tracker.updateLingerState(roiDetections);

        // Handle alerts for lingering persons
        for (int personId : lingerers) {
            const auto& tracked = tracker.getTracked();
            auto it = tracked.find(personId);
            if (it == tracked.end()) continue;

            double dwell = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - it->second.firstSeen
            ).count();

            if (alertEngine.sendAlert(frame, personId, dwell)) {
                tracker.markAlerted(personId);
            }
        }

        // Draw ROI polygon
        cv::polylines(frame, roiPoly, true, cv::Scalar(0, 255, 0), 2);

        // Draw detections
        for (const auto& det : detections) {
            cv::Scalar color = cv::Scalar(128, 128, 128); // grey = outside ROI
            for (const auto& rd : roiDetections) {
                if (rd.bbox == det.bbox) {
                    color = cv::Scalar(0, 0, 255); // red = inside ROI
                    break;
                }
            }
            cv::rectangle(frame, det.bbox, color, 2);
            cv::putText(frame,
                        "person " + std::to_string(static_cast<int>(det.confidence * 100)) + "%",
                        det.bbox.tl(), cv::FONT_HERSHEY_SIMPLEX, 0.5, color, 1);
        }

        // Show tracked linger times
        for (const auto& [id, person] : tracker.getTracked()) {
            double dwell = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - person.firstSeen
            ).count();
            std::string label = "ID:" + std::to_string(id) + " " +
                                std::to_string(static_cast<int>(dwell)) + "s";
            cv::putText(frame, label,
                        cv::Point(person.lastBbox.x, person.lastBbox.y - 10),
                        cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 255), 1);
        }

        cv::imshow("Gate Monitor", frame);
        if (cv::waitKey(1) == 27) break; // ESC to quit
    }

    cap.release();
    cv::destroyAllWindows();
    return 0;
}
