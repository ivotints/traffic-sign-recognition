#pragma once

#include "../utils/Geometry.hpp"
#include <vector>
#include <unordered_map>
#include <deque>
#include <string>

namespace traffic_sign_recognition {

/**
 * @brief Temporal data for a single track
 */
struct TemporalTrackData {
    int track_id;
    std::deque<std::pair<std::string, float>> classification_history;  // (label, confidence)
    std::string stable_label = "Unknown";
    float stable_confidence = 0.0f;
    int stable_frame_count = 0;
    int64_t last_update_timestamp = 0;

    TemporalTrackData() = default;
    explicit TemporalTrackData(int id) : track_id(id) {}
};

/**
 * @brief Temporal filter for stabilizing classification results over time
 */
class TemporalFilter {
public:
    explicit TemporalFilter(const PipelineConfig& config);
    ~TemporalFilter() = default;

    /**
     * @brief Process detections and apply temporal filtering
     * @param detections Input detections from current frame
     * @param frame_timestamp Current frame timestamp
     * @return Filtered detections with stable classifications
     */
    std::vector<SignDetection> filter(const std::vector<SignDetection>& detections,
                                     int64_t frame_timestamp);

    /**
     * @brief Get current stable classification for a track
     * @param track_id Track identifier
     * @return Pair of (label, confidence) or ("Unknown", 0.0) if not found
     */
    std::pair<std::string, float> getStableClassification(int track_id) const;

    /**
     * @brief Remove temporal data for inactive tracks
     * @param active_track_ids Set of currently active track IDs
     */
    void cleanupInactiveTracks(const std::vector<int>& active_track_ids);

    /**
     * @brief Clear all temporal data
     */
    void reset();

    /**
     * @brief Update filter configuration
     * @param config New configuration parameters
     */
    void updateConfig(const PipelineConfig& config);

    /**
     * @brief Get temporal statistics for a track
     * @param track_id Track identifier
     * @return Statistics: (total_detections, stable_duration, label_changes)
     */
    std::tuple<int, int, int> getTrackStatistics(int track_id) const;

private:
    /**
     * @brief Apply majority voting to determine stable classification
     * @param track_data Temporal data for the track
     * @param new_label New classification label
     * @param new_confidence New classification confidence
     * @return true if stable classification changed, false otherwise
     */
    bool updateStableClassification(TemporalTrackData& track_data,
                                   const std::string& new_label,
                                   float new_confidence);

    /**
     * @brief Calculate majority vote from classification history
     * @param history Classification history
     * @return Pair of (winning_label, aggregated_confidence)
     */
    std::pair<std::string, float> calculateMajorityVote(
        const std::deque<std::pair<std::string, float>>& history) const;

    /**
     * @brief Calculate weighted confidence from history
     * @param history Classification history
     * @param target_label Target label to calculate confidence for
     * @return Weighted confidence score
     */
    float calculateWeightedConfidence(
        const std::deque<std::pair<std::string, float>>& history,
        const std::string& target_label) const;

    /**
     * @brief Check if classification is stable enough
     * @param track_data Temporal track data
     * @param candidate_label Candidate label
     * @param candidate_confidence Candidate confidence
     * @return true if classification meets stability criteria
     */
    bool isClassificationStable(const TemporalTrackData& track_data,
                               const std::string& candidate_label,
                               float candidate_confidence) const;

    /**
     * @brief Apply confidence smoothing
     * @param current_confidence Current confidence
     * @param history_confidence Historical confidence
     * @param smoothing_factor Smoothing factor [0.0, 1.0]
     * @return Smoothed confidence
     */
    float smoothConfidence(float current_confidence, float history_confidence,
                          float smoothing_factor = 0.3f) const;

    /**
     * @brief Check if label transition is allowed
     * @param from_label Previous stable label
     * @param to_label New candidate label
     * @return true if transition is allowed
     */
    bool isLabelTransitionAllowed(const std::string& from_label,
                                 const std::string& to_label) const;

    PipelineConfig config_;
    std::unordered_map<int, TemporalTrackData> temporal_tracks_;

    // Additional filtering parameters
    struct FilterParameters {
        float confidence_smoothing_factor = 0.3f;     // Exponential smoothing factor
        int min_stable_frames = 2;                    // Minimum frames for stable classification (was 3)
        float label_change_penalty = 0.1f;           // Penalty factor for label changes
        float confidence_decay = 0.95f;              // Confidence decay per frame
        int max_missing_frames = 5;                  // Max frames a track can be missing
    } filter_params_;

    // Label transition rules (some transitions might be more/less likely)
    std::unordered_map<std::string, std::vector<std::string>> allowed_transitions_;

    void initializeTransitionRules();
};

} // namespace traffic_sign_recognition