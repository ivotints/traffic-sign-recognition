#include "TemporalFilter.hpp"
#include "../utils/Logger.hpp"
#include <algorithm>
#include <map>
#include <set>
#include <numeric>

namespace traffic_sign_recognition {

TemporalFilter::TemporalFilter(const PipelineConfig& config) : config_(config) {
    LOG_INFO("Initializing TemporalFilter with temporal smoothing");
    initializeTransitionRules();
}

std::vector<SignDetection> TemporalFilter::filter(const std::vector<SignDetection>& detections,
                                                 int64_t frame_timestamp) {
    std::vector<SignDetection> filtered_detections;
    filtered_detections.reserve(detections.size());

    for (const auto& detection : detections) {
        if (detection.track_id < 0) {
            // Untracked detection, pass through without filtering
            filtered_detections.push_back(detection);
            continue;
        }

        // Get or create temporal track data
        auto it = temporal_tracks_.find(detection.track_id);
        if (it == temporal_tracks_.end()) {
            temporal_tracks_[detection.track_id] = TemporalTrackData(detection.track_id);
            it = temporal_tracks_.find(detection.track_id);
        }

        TemporalTrackData& track_data = it->second;
        track_data.last_update_timestamp = frame_timestamp;

        // Update stable classification
        bool classification_changed = updateStableClassification(track_data,
                                                               detection.label,
                                                               detection.confidence);

        // Create filtered detection with stable classification
        SignDetection filtered_detection = detection;
        filtered_detection.label = track_data.stable_label;
        filtered_detection.confidence = track_data.stable_confidence;

        if (classification_changed) {
            LOG_DEBUG_F("Track %d stable classification changed to %s (%.2f)",
                        detection.track_id, track_data.stable_label.c_str(),
                        track_data.stable_confidence);
        }

        filtered_detections.push_back(filtered_detection);
    }

    return filtered_detections;
}

std::pair<std::string, float> TemporalFilter::getStableClassification(int track_id) const {
    auto it = temporal_tracks_.find(track_id);
    if (it != temporal_tracks_.end()) {
        return {it->second.stable_label, it->second.stable_confidence};
    }
    return {"Unknown", 0.0f};
}

void TemporalFilter::cleanupInactiveTracks(const std::vector<int>& active_track_ids) {
    std::set<int> active_set(active_track_ids.begin(), active_track_ids.end());

    auto it = temporal_tracks_.begin();
    while (it != temporal_tracks_.end()) {
        if (active_set.find(it->first) == active_set.end()) {
            LOG_DEBUG_F("Cleaning up inactive temporal track %d", it->first);
            it = temporal_tracks_.erase(it);
        } else {
            ++it;
        }
    }
}

void TemporalFilter::reset() {
    temporal_tracks_.clear();
    LOG_INFO("Reset all temporal filter data");
}

void TemporalFilter::updateConfig(const PipelineConfig& config) {
    config_ = config;
    LOG_DEBUG("Updated TemporalFilter configuration");
}

std::tuple<int, int, int> TemporalFilter::getTrackStatistics(int track_id) const {
    auto it = temporal_tracks_.find(track_id);
    if (it == temporal_tracks_.end()) {
        return {0, 0, 0};
    }

    const TemporalTrackData& track_data = it->second;

    int total_detections = track_data.classification_history.size();
    int stable_duration = track_data.stable_frame_count;

    // Count label changes
    int label_changes = 0;
    std::string prev_label = "";
    for (const auto& [label, confidence] : track_data.classification_history) {
        if (!prev_label.empty() && label != prev_label) {
            label_changes++;
        }
        prev_label = label;
    }

    return {total_detections, stable_duration, label_changes};
}

bool TemporalFilter::updateStableClassification(TemporalTrackData& track_data,
                                               const std::string& new_label,
                                               float new_confidence) {
    // Add new classification to history
    track_data.classification_history.push_back({new_label, new_confidence});

    // Limit history size
    if (track_data.classification_history.size() > static_cast<size_t>(config_.temporal_window_size)) {
        track_data.classification_history.pop_front();
    }

    // Calculate majority vote
    auto [majority_label, aggregated_confidence] = calculateMajorityVote(track_data.classification_history);

    // Check if classification is stable enough
    if (isClassificationStable(track_data, majority_label, aggregated_confidence)) {
        bool label_changed = (track_data.stable_label != majority_label);

        // Apply transition rules
        if (label_changed && !isLabelTransitionAllowed(track_data.stable_label, majority_label)) {
            // Transition not allowed, keep current stable label but reduce confidence
            track_data.stable_confidence *= filter_params_.label_change_penalty;
            track_data.stable_frame_count++;
            return false;
        }

        // Update stable classification
        std::string old_label = track_data.stable_label;
        track_data.stable_label = majority_label;

        // Smooth confidence
        if (label_changed) {
            track_data.stable_confidence = aggregated_confidence;
            track_data.stable_frame_count = 1;
        } else {
            track_data.stable_confidence = smoothConfidence(
                aggregated_confidence, track_data.stable_confidence, filter_params_.confidence_smoothing_factor);
            track_data.stable_frame_count++;
        }

        return label_changed;
    } else {
        // Not stable enough, decay current confidence
        track_data.stable_confidence *= filter_params_.confidence_decay;
        track_data.stable_frame_count++;
    }

    return false;
}

std::pair<std::string, float> TemporalFilter::calculateMajorityVote(
    const std::deque<std::pair<std::string, float>>& history) const {

    if (history.empty()) {
        return {"Unknown", 0.0f};
    }

    // Count votes for each label, weighted by confidence
    std::map<std::string, float> label_weights;
    std::map<std::string, int> label_counts;

    for (size_t i = 0; i < history.size(); ++i) {
        const auto& [label, confidence] = history[i];

        // Apply temporal weighting (more recent = higher weight)
        float temporal_weight = 1.0f + static_cast<float>(i) / history.size() * 0.5f;
        float weighted_confidence = confidence * temporal_weight;

        label_weights[label] += weighted_confidence;
        label_counts[label]++;
    }

    // Find label with highest weighted score
    std::string best_label = "Unknown";
    float best_score = 0.0f;

    for (const auto& [label, weight] : label_weights) {
        float count_factor = static_cast<float>(label_counts[label]) / history.size();
        float final_score = weight * count_factor;

        if (final_score > best_score) {
            best_score = final_score;
            best_label = label;
        }
    }

    // Calculate aggregated confidence
    float aggregated_confidence = calculateWeightedConfidence(history, best_label);

    return {best_label, aggregated_confidence};
}

float TemporalFilter::calculateWeightedConfidence(
    const std::deque<std::pair<std::string, float>>& history,
    const std::string& target_label) const {

    float total_confidence = 0.0f;
    float total_weight = 0.0f;

    for (size_t i = 0; i < history.size(); ++i) {
        const auto& [label, confidence] = history[i];

        if (label == target_label) {
            // More recent detections have higher weight
            float temporal_weight = 1.0f + static_cast<float>(i) / history.size();
            total_confidence += confidence * temporal_weight;
            total_weight += temporal_weight;
        }
    }

    return total_weight > 0.0f ? total_confidence / total_weight : 0.0f;
}

bool TemporalFilter::isClassificationStable(const TemporalTrackData& track_data,
                                           const std::string& candidate_label,
                                           float candidate_confidence) const {
    // Must meet minimum confidence threshold
    if (candidate_confidence < config_.temporal_confidence_threshold) {
        return false;
    }

    // Must have minimum number of detections
    if (track_data.classification_history.size() < static_cast<size_t>(filter_params_.min_stable_frames)) {
        return false;
    }

    // Check stability over recent frames
    int recent_frames = std::min(static_cast<int>(track_data.classification_history.size()),
                                filter_params_.min_stable_frames);
    int consistent_frames = 0;

    auto it = track_data.classification_history.end();
    for (int i = 0; i < recent_frames; ++i) {
        --it;
        if (it->first == candidate_label && it->second >= config_.temporal_confidence_threshold) {
            consistent_frames++;
        }
    }

    float stability_ratio = static_cast<float>(consistent_frames) / recent_frames;
    return stability_ratio >= 0.5f; // At least 50% of recent frames must be consistent (was 0.7f)
}

float TemporalFilter::smoothConfidence(float current_confidence, float history_confidence,
                                     float smoothing_factor) const {
    return smoothing_factor * current_confidence + (1.0f - smoothing_factor) * history_confidence;
}

bool TemporalFilter::isLabelTransitionAllowed(const std::string& from_label,
                                             const std::string& to_label) const {
    if (from_label == "Unknown" || to_label == "Unknown") {
        return true; // Always allow transitions to/from Unknown
    }

    if (from_label == to_label) {
        return true; // No transition
    }

    // Check if transition is explicitly allowed
    auto it = allowed_transitions_.find(from_label);
    if (it != allowed_transitions_.end()) {
        const auto& allowed = it->second;
        return std::find(allowed.begin(), allowed.end(), to_label) != allowed.end();
    }

    // By default, allow all transitions but apply penalty
    return true;
}

void TemporalFilter::initializeTransitionRules() {
    // Define which label transitions are more likely
    // In real ADAS systems, some transitions might be less likely
    // For example: Stop -> SpeedLimit is less likely than Stop -> Other

    allowed_transitions_["Stop"] = {"Other", "Unknown"};
    allowed_transitions_["Yield"] = {"Other", "Unknown"};
    allowed_transitions_["SpeedLimit"] = {"Other", "Unknown"};
    allowed_transitions_["Other"] = {"Stop", "Yield", "SpeedLimit", "Unknown"};
    allowed_transitions_["Unknown"] = {"Stop", "Yield", "SpeedLimit", "Other"};

    // Note: This is a simplified model. In practice, transition rules
    // might depend on spatial context, time of day, road type, etc.
}

} // namespace traffic_sign_recognition