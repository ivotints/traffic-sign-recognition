#pragma once

#include "../utils/Geometry.hpp"
#include <opencv2/opencv.hpp>
#include <vector>
#include <unordered_map>

namespace traffic_sign_recognition {

/**
 * @brief Track data for a single traffic sign
 */
struct TrackData {
    int track_id;
    SignDetection last_detection;
    std::vector<SignDetection> history;
    int frames_since_last_detection = 0;
    int64_t created_timestamp_ms;
    bool is_active = true;

    TrackData() = default;

    TrackData(int id, const SignDetection& detection)
        : track_id(id)
        , last_detection(detection)
        , created_timestamp_ms(detection.timestamp_ms) {
        history.push_back(detection);
    }
};

/**
 * @brief Traffic sign tracker using IoU-based association
 */
class SignTracker {
public:
    explicit SignTracker(const PipelineConfig& config);
    ~SignTracker() = default;

    /**
     * @brief Update tracker with new detections from current frame
     * @param detections New detections from current frame
     * @param frame_timestamp Current frame timestamp
     * @return Vector of tracked detections with assigned track IDs
     */
    std::vector<SignDetection> update(const std::vector<SignDetection>& detections,
                                    int64_t frame_timestamp);

    /**
     * @brief Get all currently active tracks
     * @return Vector of active track data
     */
    std::vector<TrackData> getActiveTracks() const;

    /**
     * @brief Get number of active tracks
     * @return Number of active tracks
     */
    size_t getActiveTrackCount() const;

    /**
     * @brief Clear all tracks (useful for scene changes)
     */
    void clearTracks();

    /**
     * @brief Update tracker configuration
     * @param config New configuration parameters
     */
    void updateConfig(const PipelineConfig& config);

private:
    /**
     * @brief Associate new detections with existing tracks
     * @param detections New detections
     * @return Vector of pairs (detection_index, track_id). -1 means no association
     */
    std::vector<std::pair<int, int>> associateDetectionsToTracks(
        const std::vector<SignDetection>& detections);

    /**
     * @brief Create new tracks for unassociated detections
     * @param detections All detections
     * @param associations Association results
     * @param frame_timestamp Current frame timestamp
     */
    void createNewTracks(const std::vector<SignDetection>& detections,
                        const std::vector<std::pair<int, int>>& associations,
                        int64_t frame_timestamp);

    /**
     * @brief Update existing tracks with associated detections
     * @param detections All detections
     * @param associations Association results
     * @param frame_timestamp Current frame timestamp
     */
    void updateExistingTracks(const std::vector<SignDetection>& detections,
                            const std::vector<std::pair<int, int>>& associations,
                            int64_t frame_timestamp);

    /**
     * @brief Remove tracks that haven't been updated for too long
     * @param frame_timestamp Current frame timestamp
     */
    void removeStaleTrackss(int64_t frame_timestamp);

    /**
     * @brief Calculate IoU between detection and track
     * @param detection New detection
     * @param track Existing track
     * @return IoU value [0.0, 1.0]
     */
    float calculateIoU(const SignDetection& detection, const TrackData& track);

    /**
     * @brief Predict track position for current frame
     * @param track Track to predict
     * @return Predicted bounding box
     */
    cv::Rect predictTrackPosition(const TrackData& track);

    /**
     * @brief Calculate track velocity (basic linear prediction)
     * @param track Track data
     * @return Velocity vector (dx, dy) in pixels per frame
     */
    cv::Point2f calculateTrackVelocity(const TrackData& track);

    /**
     * @brief Smooth detection confidence using track history
     * @param track Track data
     * @param new_confidence New detection confidence
     * @return Smoothed confidence
     */
    float smoothConfidence(const TrackData& track, float new_confidence);

    PipelineConfig config_;
    std::unordered_map<int, TrackData> tracks_;
    int next_track_id_ = 0;

    // Tracking parameters
    static constexpr int MAX_TRACK_HISTORY_SIZE = 10;
    static constexpr int MIN_DETECTIONS_FOR_VELOCITY = 3;
};

} // namespace traffic_sign_recognition