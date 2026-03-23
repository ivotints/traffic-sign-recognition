#include <gtest/gtest.h>
#include "../src/classifier/SignClassifier.hpp"

using namespace traffic_sign_recognition;

class SignClassifierTest : public ::testing::Test {
protected:
    void SetUp() override {
        config_ = PipelineConfig{};
        config_.classification_threshold = 0.5f;
        config_.model_path = ""; // Use traditional methods

        classifier_ = std::make_unique<SignClassifier>(config_);
        ASSERT_TRUE(classifier_->initialize());
    }

    PipelineConfig config_;
    std::unique_ptr<SignClassifier> classifier_;
};

TEST_F(SignClassifierTest, InitializationSucceeds) {
    EXPECT_FALSE(classifier_->isModelLoaded()); // No model path provided
}

TEST_F(SignClassifierTest, ClassifyValidROI) {
    // Create a test frame
    cv::Mat test_frame(200, 200, CV_8UC3, cv::Scalar(100, 100, 100));

    // Create a red circular region (simulating a stop sign)
    cv::circle(test_frame, cv::Point(100, 100), 40, cv::Scalar(0, 0, 255), -1);

    cv::Rect roi(60, 60, 80, 80);
    auto detection = classifier_->classify(test_frame, roi);

    EXPECT_GE(detection.confidence, 0.0f);
    EXPECT_LE(detection.confidence, 1.0f);
    EXPECT_FALSE(detection.label.empty());
    EXPECT_EQ(detection.bbox, roi);
}

TEST_F(SignClassifierTest, InvalidROIHandling) {
    cv::Mat test_frame(100, 100, CV_8UC3, cv::Scalar(100, 100, 100));

    // ROI outside frame bounds
    cv::Rect invalid_roi(150, 150, 50, 50);
    auto detection = classifier_->classify(test_frame, invalid_roi);

    EXPECT_EQ(detection.label, "Other");
    EXPECT_FLOAT_EQ(detection.confidence, 0.0f);
}

TEST_F(SignClassifierTest, ConfigurationUpdate) {
    PipelineConfig new_config = config_;
    new_config.classification_threshold = 0.7f;

    EXPECT_NO_THROW(classifier_->updateConfig(new_config));
}

TEST_F(SignClassifierTest, EmptyFrameHandling) {
    cv::Mat empty_frame;
    cv::Rect roi(10, 10, 20, 20);

    // Should not crash with empty frame
    EXPECT_NO_THROW({
        auto detection = classifier_->classify(empty_frame, roi);
    });
}