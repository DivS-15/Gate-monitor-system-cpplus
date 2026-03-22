#pragma once

#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <vector>
#include <string>

struct Detection {
    cv::Rect bbox;
    float confidence;
    int classId;
};

class Detector {
public:
    bool init(const std::string& modelPath, int inputWidth, int inputHeight,
              float confThreshold, float nmsThreshold, float minAspectRatio = 1.2f);

    std::vector<Detection> detectPersons(const cv::Mat& frame);

private:
    cv::dnn::Net net_;
    int inputWidth_;
    int inputHeight_;
    float confThreshold_;
    float nmsThreshold_;
    float minAspectRatio_;

    std::vector<Detection> parseYoloOutput(const std::vector<cv::Mat>& outputs,
                                           int frameWidth, int frameHeight);

    friend class DetectorTest;
};
