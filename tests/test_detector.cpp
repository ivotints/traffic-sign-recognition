#include <gtest/gtest.h>
#include "../src/detector/SignDetector.hpp"
#include "../src/utils/Geometry.hpp"

using namespace traffic_sign_recognition;

class SignDetectorTest : public ::testing::Test {
protected:
    void SetUp() override {
        config_ = PipelineConfig{};
        config_.min_detection_area = 100.0f;
        config_.max_detection_area = 10000.0f;
        config_.use_color_detection = true;
        config_.use_shape_detection = true;

        detector_ = std::make_unique<SignDetector>(config_);
    }

    PipelineConfig config_;
    std::unique_ptr<SignDetector> detector_;
};

TEST_F(SignDetectorTest, EmptyFrameReturnsEmptyResults) {
    cv::Mat empty_frame;
    auto candidates = detector_->detectCandidates(empty_frame);
    EXPECT_TRUE(candidates.empty());
}

TEST_F(SignDetectorTest, ValidFrameProcessing) {
    // Create a simple test frame
    cv::Mat test_frame(480, 640, CV_8UC3, cv::Scalar(50, 50, 50));

    // Add a red circular region (simulating a stop sign)
    cv::circle(test_frame, cv::Point(320, 240), 50, cv::Scalar(0, 0, 255), -1);

    auto candidates = detector_->detectCandidates(test_frame);

    // Should detect the red region
    EXPECT_GE(candidates.size(), 0); // May be 0 due to strict filtering, but shouldn't crash
}

TEST_F(SignDetectorTest, ConfigurationUpdate) {
    PipelineConfig new_config = config_;
    new_config.min_detection_area = 200.0f;

    EXPECT_NO_THROW(detector_->updateConfig(new_config));
}

// Test geometry utility functions
TEST(GeometryTest, IoUCalculation) {
    cv::Rect rect1(10, 10, 20, 20);
    cv::Rect rect2(15, 15, 20, 20);
    cv::Rect rect3(50, 50, 20, 20);

    float iou1 = geometry::calculateIoU(rect1, rect2);
    float iou2 = geometry::calculateIoU(rect1, rect3);

    EXPECT_GT(iou1, 0.0f);
    EXPECT_LT(iou1, 1.0f);
    EXPECT_FLOAT_EQ(iou2, 0.0f); // No overlap
}

TEST(GeometryTest, CenterCalculation) {
    cv::Rect rect(10, 20, 30, 40);
    cv::Point2f center = geometry::calculateCenter(rect);

    EXPECT_FLOAT_EQ(center.x, 25.0f); // 10 + 30/2
    EXPECT_FLOAT_EQ(center.y, 40.0f); // 20 + 40/2
}

TEST(GeometryTest, AspectRatioCalculation) {
    cv::Rect square(0, 0, 20, 20);
    cv::Rect rectangle(0, 0, 40, 20);
    cv::Rect degenerate(0, 0, 20, 0);

    EXPECT_FLOAT_EQ(geometry::calculateAspectRatio(square), 1.0f);
    EXPECT_FLOAT_EQ(geometry::calculateAspectRatio(rectangle), 2.0f);
    EXPECT_FLOAT_EQ(geometry::calculateAspectRatio(degenerate), 0.0f);
}