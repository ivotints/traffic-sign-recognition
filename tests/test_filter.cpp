#include <gtest/gtest.h>
#include "../src/postprocess/TemporalFilter.hpp"

using namespace traffic_sign_recognition;

class TemporalFilterTest : public ::testing::Test {
protected:
    void SetUp() override {
        config_ = PipelineConfig{};
        config_.temporal_window_size = 5;
        config_.temporal_confidence_threshold = 0.6f;

        filter_ = std::make_unique<TemporalFilter>(config_);
    }

    SignDetection createTestDetection(int track_id, const std::string& label,
                                    float confidence = 0.8f) {
        SignDetection detection;
        detection.track_id = track_id;
        detection.label = label;
        detection.confidence = confidence;
        detection.bbox = cv::Rect(10, 10, 50, 50);
        return detection;
    }

    PipelineConfig config_;
    std::unique_ptr<TemporalFilter> filter_;
};

TEST_F(TemporalFilterTest, EmptyDetectionsReturnsEmpty) {
    std::vector<SignDetection> detections;
    auto filtered = filter_->filter(detections, 0);
    EXPECT_TRUE(filtered.empty());
}

TEST_F(TemporalFilterTest, UntrackedDetectionPassesThrough) {
    std::vector<SignDetection> detections;
    detections.push_back(createTestDetection(-1, "Stop")); // Untracked

    auto filtered = filter_->filter(detections, 0);

    EXPECT_EQ(filtered.size(), 1);
    EXPECT_EQ(filtered[0].label, "Stop");
    EXPECT_EQ(filtered[0].track_id, -1);
}

TEST_F(TemporalFilterTest, ConsistentClassificationStabilizes) {
    const int track_id = 1;

    // Send multiple consistent classifications
    for (int i = 0; i < 5; ++i) {
        std::vector<SignDetection> detections;
        detections.push_back(createTestDetection(track_id, "Stop", 0.9f));

        auto filtered = filter_->filter(detections, i * 100);
        EXPECT_EQ(filtered.size(), 1);
        EXPECT_EQ(filtered[0].track_id, track_id);
        // After several frames, should stabilize to "Stop"
        if (i >= 3) {
            EXPECT_EQ(filtered[0].label, "Stop");
        }
    }
}

TEST_F(TemporalFilterTest, InconsistentClassificationFiltered) {
    const int track_id = 2;

    std::vector<std::string> labels = {"Stop", "Yield", "Stop", "SpeedLimit", "Stop"};

    for (size_t i = 0; i < labels.size(); ++i) {
        std::vector<SignDetection> detections;
        detections.push_back(createTestDetection(track_id, labels[i], 0.7f));

        auto filtered = filter_->filter(detections, i * 100);
        EXPECT_EQ(filtered.size(), 1);
        // The filter should eventually stabilize on the majority vote (Stop appears 3 times)
    }

    // Check final stable classification
    auto [stable_label, stable_conf] = filter_->getStableClassification(track_id);
    // Should be "Stop" as it's the majority
    EXPECT_EQ(stable_label, "Stop");
}

TEST_F(TemporalFilterTest, CleanupInactiveTracksWorks) {
    // Create detections for multiple tracks
    std::vector<SignDetection> detections;
    detections.push_back(createTestDetection(1, "Stop"));
    detections.push_back(createTestDetection(2, "Yield"));

    filter_->filter(detections, 0);

    // Now only track 1 is active
    std::vector<int> active_tracks = {1};
    filter_->cleanupInactiveTracks(active_tracks);

    // Track 2 should be cleaned up
    auto [label1, conf1] = filter_->getStableClassification(1);
    auto [label2, conf2] = filter_->getStableClassification(2);

    EXPECT_NE(label1, "Unknown"); // Track 1 should exist
    EXPECT_EQ(label2, "Unknown"); // Track 2 should be cleaned up
}

TEST_F(TemporalFilterTest, ResetClearsAllData) {
    // Create some temporal data
    std::vector<SignDetection> detections;
    detections.push_back(createTestDetection(1, "Stop"));
    filter_->filter(detections, 0);

    auto [label_before, conf_before] = filter_->getStableClassification(1);
    EXPECT_NE(label_before, "Unknown");

    // Reset and check
    filter_->reset();
    auto [label_after, conf_after] = filter_->getStableClassification(1);
    EXPECT_EQ(label_after, "Unknown");
    EXPECT_FLOAT_EQ(conf_after, 0.0f);
}