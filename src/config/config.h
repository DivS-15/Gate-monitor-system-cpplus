#pragma once

#include <opencv2/core.hpp>
#include <cstdlib>
#include <string>
#include <vector>

struct Config {
  // RTSP — password loaded from RTSP_PASSWORD env var
  std::string rtspUrl = buildRtspUrl();

  static std::string buildRtspUrl() {
    const char* pass = std::getenv("RTSP_PASSWORD");
    const char* ip = std::getenv("RTSP_IP");
    std::string password = pass ? pass : "";
    std::string host = ip ? ip : "";
    return "rtsp://admin:" + password + "@" + host + ":554/cam/"
           "realmonitor?channel=4&subtype=0";
  }

  // Model
  std::string modelPath = "models/yolov8s.onnx";
  int inputWidth = 640;
  int inputHeight = 640;
  float confidenceThreshold = 0.65f;
  float nmsThreshold = 0.45f;

  // Detection
  int inferenceInterval = 3;   // run inference every Nth frame
  float minAspectRatio = 1.2f; // person bbox should be taller than wide (h/w)

  // ROI — gate region as polygon (normalized 0.0–1.0)
  // Diagonal gate: 4 corners following the gate shape in the camera view
  std::vector<cv::Point2f> roiPolygonNorm = {
      {0.05f, 0.20f},  // top-left
      {0.70f, 0.12f},  // top-right
      {0.85f, 0.92f},  // bottom-right
      {0.15f, 0.98f},  // bottom-left
  };

  // Linger
  double lingerThresholdSec = 10.0;
  double disappearanceToleranceSec = 3.0;

  // Alert
  std::string snapshotDir = "output/snapshots";
  double alertCooldownSec = 300.0; // 5 minutes

  std::vector<cv::Point> getAbsoluteROI(int frameWidth, int frameHeight) const {
    std::vector<cv::Point> poly;
    for (const auto& pt : roiPolygonNorm) {
      poly.emplace_back(
          static_cast<int>(pt.x * frameWidth),
          static_cast<int>(pt.y * frameHeight));
    }
    return poly;
  }
};
