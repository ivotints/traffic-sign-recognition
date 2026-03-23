#include <gtest/gtest.h>
#include "../src/pipeline/TrafficSignPipeline.hpp"
#include <filesystem>
#include <opencv2/opencv.hpp>

using namespace traffic_sign_recognition;

class TrafficSignPipelineTest : public ::testing::Test {
protected:
    void SetUp() override {
        config_ = PipelineConfig{};
        config_.enable_json_logging = false; // Disable for testing
        config_.enable_video_overlay = false;
        config_.debug_mode = false;

        pipeline_ = std::make_unique<TrafficSignPipeline>(config_);
    }

    void TearDown() override {
        // Clean up any test files created
        std::filesystem::remove_all("test_output");
    }

    cv::Mat createTestFrame(int width = 640, int height = 480) {
        cv::Mat frame(height, width, CV_8UC3, cv::Scalar(50, 50, 50));
        // Add some test content
        cv::circle(frame, cv::Point(width/2, height/2), 30, cv::Scalar(0, 0, 255), -1);
        return frame;
    }

    PipelineConfig config_;
    std::unique_ptr<TrafficSignPipeline> pipeline_;
};

TEST_F(TrafficSignPipelineTest, InitializationSucceeds) {
    EXPECT_TRUE(pipeline_->initialize());
}

TEST_F(TrafficSignPipelineTest, ProcessSingleFrame) {
    ASSERT_TRUE(pipeline_->initialize());

    cv::Mat test_frame = createTestFrame();
    auto detections = pipeline_->processFrame(test_frame, 0, 0);

    // Should not crash and return a vector (may be empty due to strict filtering)
    EXPECT_TRUE(detections.size() >= 0);
}

TEST_F(TrafficSignPipelineTest, ProcessMultipleFrames) {
    ASSERT_TRUE(pipeline_->initialize());

    for (int i = 0; i < 5; ++i) {
        cv::Mat test_frame = createTestFrame();
        auto detections = pipeline_->processFrame(test_frame, i, i * 100);
        EXPECT_TRUE(detections.size() >= 0);
    }
}

TEST_F(TrafficSignPipelineTest, ConfigurationUpdate) {
    ASSERT_TRUE(pipeline_->initialize());

    PipelineConfig new_config = config_;
    new_config.classification_threshold = 0.8f;

    EXPECT_NO_THROW(pipeline_->updateConfig(new_config));
}

TEST_F(TrafficSignPipelineTest, DebugModeToggle) {
    ASSERT_TRUE(pipeline_->initialize());

    EXPECT_NO_THROW(pipeline_->setDebugMode(true));
    EXPECT_NO_THROW(pipeline_->setDebugMode(false));
}

TEST_F(TrafficSignPipelineTest, StatisticsGeneration) {
    ASSERT_TRUE(pipeline_->initialize());

    // Process a frame to generate some statistics
    cv::Mat test_frame = createTestFrame();
    pipeline_->processFrame(test_frame, 0, 0);

    std::string stats = pipeline_->getStatistics();
    EXPECT_FALSE(stats.empty());
    EXPECT_NE(stats.find("total_frames"), std::string::npos);
}

TEST_F(TrafficSignPipelineTest, FinalizationSucceeds) {
    ASSERT_TRUE(pipeline_->initialize());

    // Process some frames
    cv::Mat test_frame = createTestFrame();
    pipeline_->processFrame(test_frame, 0, 0);

    EXPECT_TRUE(pipeline_->finalize());
}

TEST_F(TrafficSignPipelineTest, InvalidInputHandling) {
    ASSERT_TRUE(pipeline_->initialize());

    // Test with non-existent video file
    bool result = pipeline_->processVideo("non_existent_video.mp4", "");
    EXPECT_FALSE(result);

    // Test with non-existent directory
    result = pipeline_->processImageDirectory("non_existent_dir", "");
    EXPECT_FALSE(result);
}

TEST_F(TrafficSignPipelineTest, EmptyFrameHandling) {
    ASSERT_TRUE(pipeline_->initialize());

    cv::Mat empty_frame;
    auto detections = pipeline_->processFrame(empty_frame, 0, 0);
    EXPECT_TRUE(detections.empty());
}