#pragma once

#include <opencv2/core.hpp>
#include <chrono>
#include <unordered_map>
#include <vector>
#include "detector/detector.h"

struct TrackedPerson {
    cv::Rect lastBbox;
    std::chrono::steady_clock::time_point firstSeen;
    std::chrono::steady_clock::time_point lastSeen;
    bool alertTriggered = false;
};

class Tracker {
public:
    Tracker(double lingerThresholdSec, double disappearanceToleranceSec);

    // Update tracker state with current detections inside ROI.
    // Returns list of person IDs that have exceeded the linger threshold.
    std::vector<int> updateLingerState(const std::vector<Detection>& roiDetections);

    const std::unordered_map<int, TrackedPerson>& getTracked() const { return tracked_; }

    void markAlerted(int personId);

private:
    double lingerThresholdSec_;
    double disappearanceToleranceSec_;
    std::unordered_map<int, TrackedPerson> tracked_;
    int nextId_ = 0;

    int findClosestMatch(const cv::Rect& bbox) const;
};
