#include <gtest/gtest.h>
#include <fstream>
#include "detector/detector.h"

// Friend class to access private parseYoloOutput
class DetectorTest : public ::testing::Test {
protected:
    Detector detector_;

    void SetUp() override {
        detector_.inputWidth_ = 640;
        detector_.inputHeight_ = 640;
        detector_.confThreshold_ = 0.5f;
        detector_.nmsThreshold_ = 0.45f;
        detector_.minAspectRatio_ = 1.2f;
    }

    std::vector<Detection> callParseYoloOutput(const std::vector<cv::Mat>& outputs,
                                                int frameWidth, int frameHeight) {
        return detector_.parseYoloOutput(outputs, frameWidth, frameHeight);
    }

    // Build a synthetic YOLOv8 output tensor: shape [1, 84, N]
    // 84 = 4 bbox (cx, cy, w, h) + 80 class scores
    // Each column is one detection
    cv::Mat makeFakeOutput(const std::vector<std::array<float, 84>>& detections) {
        int numDets = static_cast<int>(detections.size());
        int dims[] = {1, 84, numDets};
        cv::Mat output(3, dims, CV_32F, cv::Scalar(0));

        for (int d = 0; d < numDets; d++) {
            for (int c = 0; c < 84; c++) {
                output.at<float>(0, c, d) = detections[d][c];
            }
        }
        return output;
    }

    // Helper: create a single person detection entry
    // cx, cy, w, h in model coords (0-640), confidence for person class
    std::array<float, 84> makePersonDetection(float cx, float cy, float w, float h, float conf) {
        std::array<float, 84> det{};
        det[0] = cx;
        det[1] = cy;
        det[2] = w;
        det[3] = h;
        det[4] = conf; // class 0 = person
        return det;
    }

    // Helper: create a non-person detection (e.g. class 2 = car)
    std::array<float, 84> makeNonPersonDetection(float cx, float cy, float w, float h,
                                                  float conf, int classId) {
        std::array<float, 84> det{};
        det[0] = cx;
        det[1] = cy;
        det[2] = w;
        det[3] = h;
        det[4 + classId] = conf;
        return det;
    }
};

// --- parseYoloOutput tests ---

TEST_F(DetectorTest, EmptyOutputReturnsNoDetections) {
    auto output = makeFakeOutput({});
    // Empty tensor: [1, 84, 0] — but OpenCV can't do 0-size dim easily
    // So test with a detection below threshold instead
    auto det = makePersonDetection(320, 320, 100, 200, 0.1f); // below 0.5 threshold
    auto tensor = makeFakeOutput({det});
    auto results = callParseYoloOutput({tensor}, 640, 480);
    EXPECT_TRUE(results.empty());
}

TEST_F(DetectorTest, SinglePersonAboveThreshold) {
    auto det = makePersonDetection(320, 320, 80, 160, 0.9f);
    auto tensor = makeFakeOutput({det});
    auto results = callParseYoloOutput({tensor}, 640, 640);

    ASSERT_EQ(results.size(), 1);
    EXPECT_EQ(results[0].classId, 0);
    EXPECT_FLOAT_EQ(results[0].confidence, 0.9f);
}

TEST_F(DetectorTest, PersonBelowThresholdFiltered) {
    auto det = makePersonDetection(320, 320, 80, 160, 0.3f);
    auto tensor = makeFakeOutput({det});
    auto results = callParseYoloOutput({tensor}, 640, 640);
    EXPECT_TRUE(results.empty());
}

TEST_F(DetectorTest, NonPersonClassFiltered) {
    // Class 2 (car) with high confidence
    auto det = makeNonPersonDetection(320, 320, 100, 100, 0.95f, 2);
    auto tensor = makeFakeOutput({det});
    auto results = callParseYoloOutput({tensor}, 640, 640);
    EXPECT_TRUE(results.empty());
}

TEST_F(DetectorTest, AspectRatioFilterRejectsBike) {
    // Wide bbox: w=200, h=100 → aspect ratio 0.5, below 1.2 threshold
    auto det = makePersonDetection(320, 320, 200, 100, 0.9f);
    auto tensor = makeFakeOutput({det});
    auto results = callParseYoloOutput({tensor}, 640, 640);
    EXPECT_TRUE(results.empty());
}

TEST_F(DetectorTest, AspectRatioFilterAcceptsTallPerson) {
    // Tall bbox: w=80, h=200 → aspect ratio 2.5, above 1.2 threshold
    auto det = makePersonDetection(320, 320, 80, 200, 0.9f);
    auto tensor = makeFakeOutput({det});
    auto results = callParseYoloOutput({tensor}, 640, 640);
    ASSERT_EQ(results.size(), 1);
}

TEST_F(DetectorTest, AspectRatioAtBoundaryRejected) {
    // Exactly at threshold: w=100, h=120 → ratio 1.2, should pass (>=)
    // Actually w=100, h=119 → ratio 1.19, should fail
    auto det = makePersonDetection(320, 320, 100, 119, 0.9f);
    auto tensor = makeFakeOutput({det});
    auto results = callParseYoloOutput({tensor}, 640, 640);
    EXPECT_TRUE(results.empty());
}

TEST_F(DetectorTest, AspectRatioAtBoundaryAccepted) {
    // w=100, h=120 → ratio 1.2, exactly at threshold, should pass
    auto det = makePersonDetection(320, 320, 100, 120, 0.9f);
    auto tensor = makeFakeOutput({det});
    auto results = callParseYoloOutput({tensor}, 640, 640);
    ASSERT_EQ(results.size(), 1);
}

TEST_F(DetectorTest, BboxScalesToFrameSize) {
    // Model input is 640x640, frame is 1280x720
    // Detection at cx=320, cy=320, w=60, h=200 in model coords
    // Scales to: x=(320-30)*2=580, y=(320-100)*1.125=247, w=120, h=225
    // Aspect ratio: 225/120 = 1.875, passes filter
    auto det = makePersonDetection(320, 320, 60, 200, 0.9f);
    auto tensor = makeFakeOutput({det});
    auto results = callParseYoloOutput({tensor}, 1280, 720);

    ASSERT_EQ(results.size(), 1);
    EXPECT_EQ(results[0].bbox.x, 580);
    EXPECT_EQ(results[0].bbox.width, 120);
}

TEST_F(DetectorTest, BboxClampedToFrameBounds) {
    // Detection near edge: cx=620, cy=620, w=100, h=200
    // In 640x640 frame, right edge would go past frame
    auto det = makePersonDetection(620, 600, 100, 200, 0.9f);
    auto tensor = makeFakeOutput({det});
    auto results = callParseYoloOutput({tensor}, 640, 640);

    ASSERT_EQ(results.size(), 1);
    // Bbox should not exceed frame dimensions
    EXPECT_LE(results[0].bbox.x + results[0].bbox.width, 640);
    EXPECT_LE(results[0].bbox.y + results[0].bbox.height, 640);
}

TEST_F(DetectorTest, MultiplePersonsDetected) {
    auto det1 = makePersonDetection(100, 200, 60, 150, 0.9f);
    auto det2 = makePersonDetection(400, 300, 70, 180, 0.85f);
    auto tensor = makeFakeOutput({det1, det2});
    auto results = callParseYoloOutput({tensor}, 640, 640);

    // Both should be detected (non-overlapping, so NMS won't suppress)
    ASSERT_EQ(results.size(), 2);
}

TEST_F(DetectorTest, NMSSuppressesOverlappingDetections) {
    // Two nearly identical detections — NMS should keep only the higher confidence one
    auto det1 = makePersonDetection(320, 320, 80, 200, 0.9f);
    auto det2 = makePersonDetection(322, 322, 80, 200, 0.7f);
    auto tensor = makeFakeOutput({det1, det2});
    auto results = callParseYoloOutput({tensor}, 640, 640);

    ASSERT_EQ(results.size(), 1);
    EXPECT_FLOAT_EQ(results[0].confidence, 0.9f);
}

TEST_F(DetectorTest, MixedClassesOnlyReturnsPerson) {
    auto person = makePersonDetection(100, 200, 60, 150, 0.9f);
    auto car = makeNonPersonDetection(400, 300, 200, 100, 0.95f, 2);
    auto dog = makeNonPersonDetection(300, 400, 80, 60, 0.8f, 16);
    auto tensor = makeFakeOutput({person, car, dog});
    auto results = callParseYoloOutput({tensor}, 640, 640);

    ASSERT_EQ(results.size(), 1);
    EXPECT_EQ(results[0].classId, 0);
}

// --- init tests ---

TEST_F(DetectorTest, InitFailsWithInvalidModel) {
    Detector d;
    EXPECT_ANY_THROW(d.init("nonexistent_model.onnx", 640, 640, 0.5f, 0.45f));
}

TEST_F(DetectorTest, InitSucceedsWithValidModel) {
    Detector d;
    // Only run if model exists
    std::ifstream f("models/yolov8s.onnx");
    if (f.good()) {
        EXPECT_TRUE(d.init("models/yolov8s.onnx", 640, 640, 0.5f, 0.45f));
    } else {
        GTEST_SKIP() << "Model file not found, skipping";
    }
}
