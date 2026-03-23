#include <gtest/gtest.h>
#include "../src/tracking/SignTracker.hpp"
#include "../src/utils/Geometry.hpp"

using namespace traffic_sign_recognition;

class SignTrackerTest : public ::testing::Test {
protected:
    void SetUp() override {
        config_ = PipelineConfig{};
        config_.iou_threshold = 0.3f;
        config_.max_frames_to_track = 5;

        tracker_ = std::make_unique<SignTracker>(config_);
    }

    SignDetection createTestDetection(int x, int y, int w, int h,
                                    const std::string& label = "Stop",
                                    float confidence = 0.8f) {
        return SignDetection(cv::Rect(x, y, w, h), label, confidence);
    }

    PipelineConfig config_;
    std::unique_ptr<SignTracker> tracker_;
};

TEST_F(SignTrackerTest, EmptyDetectionsReturnsEmpty) {
    std::vector<SignDetection> detections;
    auto tracked = tracker_->update(detections, 0);
    EXPECT_TRUE(tracked.empty());
}

TEST_F(SignTrackerTest, SingleDetectionCreatesTrack) {
    std::vector<SignDetection> detections;
    detections.push_back(createTestDetection(10, 10, 50, 50));

    auto tracked = tracker_->update(detections, 0);

    EXPECT_EQ(tracked.size(), 1);
    EXPECT_GE(tracked[0].track_id, 0);
    EXPECT_EQ(tracker_->getActiveTrackCount(), 1);
}

TEST_F(SignTrackerTest, ConsistentDetectionMaintainsTrack) {
    // First frame
    std::vector<SignDetection> detections1;
    detections1.push_back(createTestDetection(10, 10, 50, 50));
    auto tracked1 = tracker_->update(detections1, 0);

    // Second frame with similar detection
    std::vector<SignDetection> detections2;
    detections2.push_back(createTestDetection(12, 12, 50, 50)); // Slightly moved
    auto tracked2 = tracker_->update(detections2, 100);

    EXPECT_EQ(tracked1.size(), 1);
    EXPECT_EQ(tracked2.size(), 1);
    EXPECT_EQ(tracked1[0].track_id, tracked2[0].track_id); // Same track ID
}

TEST_F(SignTrackerTest, MultipleDetectionsCreateMultipleTracks) {
    std::vector<SignDetection> detections;
    detections.push_back(createTestDetection(10, 10, 50, 50, "Stop"));
    detections.push_back(createTestDetection(100, 100, 40, 40, "Yield"));

    auto tracked = tracker_->update(detections, 0);

    EXPECT_EQ(tracked.size(), 2);
    EXPECT_NE(tracked[0].track_id, tracked[1].track_id); // Different track IDs
    EXPECT_EQ(tracker_->getActiveTrackCount(), 2);
}

TEST_F(SignTrackerTest, ClearTracksResetsState) {
    // Create some tracks
    std::vector<SignDetection> detections;
    detections.push_back(createTestDetection(10, 10, 50, 50));
    tracker_->update(detections, 0);

    EXPECT_EQ(tracker_->getActiveTrackCount(), 1);

    // Clear tracks
    tracker_->clearTracks();
    EXPECT_EQ(tracker_->getActiveTrackCount(), 0);
}