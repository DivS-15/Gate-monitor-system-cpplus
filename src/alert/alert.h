#pragma once

#include <opencv2/core.hpp>
#include <string>
#include <chrono>

class AlertEngine {
public:
    AlertEngine(const std::string& snapshotDir, double cooldownSec);

    // Returns true if an alert was sent (not on cooldown)
    bool sendAlert(const cv::Mat& frame, int personId, double dwellTimeSec);

private:
    std::string snapshotDir_;
    double cooldownSec_;
    std::chrono::steady_clock::time_point lastAlertTime_;
    bool hasSentAlert_ = false;

    std::string saveSnapshot(const cv::Mat& frame);
};
