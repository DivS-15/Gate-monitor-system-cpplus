#include "alert/alert.h"
#include <opencv2/imgcodecs.hpp>
#include <iostream>
#include <ctime>
#include <sstream>
#include <iomanip>
#include <filesystem>

AlertEngine::AlertEngine(const std::string& snapshotDir, double cooldownSec)
    : snapshotDir_(snapshotDir)
    , cooldownSec_(cooldownSec) {}

bool AlertEngine::sendAlert(const cv::Mat& frame, int personId, double dwellTimeSec) {
    auto now = std::chrono::steady_clock::now();

    if (hasSentAlert_) {
        double elapsed = std::chrono::duration<double>(now - lastAlertTime_).count();
        if (elapsed < cooldownSec_) {
            return false;
        }
    }

    std::string path = saveSnapshot(frame);
    if (path.empty()) return false;

    // Stage 1: just log the alert. Email sending comes in Stage 3.
    std::cout << "[Alert] Person " << personId
              << " lingered " << dwellTimeSec << "s — snapshot: " << path << "\n";

    lastAlertTime_ = now;
    hasSentAlert_ = true;
    return true;
}

std::string AlertEngine::saveSnapshot(const cv::Mat& frame) {
    std::filesystem::create_directories(snapshotDir_);

    auto t = std::time(nullptr);
    std::ostringstream oss;
    oss << snapshotDir_ << "/gate_"
        << std::put_time(std::localtime(&t), "%Y%m%d_%H%M%S")
        << ".jpg";

    std::string path = oss.str();
    if (!cv::imwrite(path, frame)) {
        std::cerr << "[Alert] Failed to save snapshot: " << path << "\n";
        return "";
    }

    return path;
}
