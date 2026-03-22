#include "tracking/tracker.h"
#include <iostream>
#include <algorithm>

Tracker::Tracker(double lingerThresholdSec, double disappearanceToleranceSec)
    : lingerThresholdSec_(lingerThresholdSec)
    , disappearanceToleranceSec_(disappearanceToleranceSec) {}

static double iou(const cv::Rect& a, const cv::Rect& b) {
    int interArea = (a & b).area();
    int unionArea = a.area() + b.area() - interArea;
    if (unionArea <= 0) return 0.0;
    return static_cast<double>(interArea) / unionArea;
}

int Tracker::findClosestMatch(const cv::Rect& bbox) const {
    int bestId = -1;
    double bestIou = 0.3; // minimum IoU to consider a match
    for (const auto& [id, person] : tracked_) {
        double score = iou(bbox, person.lastBbox);
        if (score > bestIou) {
            bestIou = score;
            bestId = id;
        }
    }
    return bestId;
}

std::vector<int> Tracker::updateLingerState(const std::vector<Detection>& roiDetections) {
    auto now = std::chrono::steady_clock::now();
    std::vector<int> lingerers;

    // Track which existing IDs got matched this frame
    std::vector<bool> matched(roiDetections.size(), false);
    std::vector<int> matchedIds;

    // Match each detection to existing tracked persons
    for (size_t i = 0; i < roiDetections.size(); i++) {
        int id = findClosestMatch(roiDetections[i].bbox);
        if (id >= 0) {
            // Update existing
            tracked_[id].lastBbox = roiDetections[i].bbox;
            tracked_[id].lastSeen = now;
            matched[i] = true;
            matchedIds.push_back(id);
        }
    }

    // Create new entries for unmatched detections
    for (size_t i = 0; i < roiDetections.size(); i++) {
        if (!matched[i]) {
            TrackedPerson p;
            p.lastBbox = roiDetections[i].bbox;
            p.firstSeen = now;
            p.lastSeen = now;
            tracked_[nextId_] = p;
            matchedIds.push_back(nextId_);
            nextId_++;
        }
    }

    // Prune stale entries and check for lingerers
    auto it = tracked_.begin();
    while (it != tracked_.end()) {
        double elapsed = std::chrono::duration<double>(now - it->second.lastSeen).count();

        if (elapsed > disappearanceToleranceSec_) {
            // Person disappeared beyond tolerance — remove
            it = tracked_.erase(it);
            continue;
        }

        // Check if this person has lingered long enough
        double dwellTime = std::chrono::duration<double>(now - it->second.firstSeen).count();
        if (dwellTime >= lingerThresholdSec_ && !it->second.alertTriggered) {
            lingerers.push_back(it->first);
            std::cout << "[Tracker] Person " << it->first
                      << " lingering for " << dwellTime << "s\n";
        }

        ++it;
    }

    return lingerers;
}

void Tracker::markAlerted(int personId) {
    auto it = tracked_.find(personId);
    if (it != tracked_.end()) {
        it->second.alertTriggered = true;
    }
}
