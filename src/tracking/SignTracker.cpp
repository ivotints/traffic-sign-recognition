#include "SignTracker.hpp"
#include "../utils/Logger.hpp"
#include "../utils/Geometry.hpp"
#include <algorithm>

namespace traffic_sign_recognition {

SignTracker::SignTracker(const PipelineConfig& config) : config_(config) {
    LOG_INFO("Initializing SignTracker with IoU-based association");
}

std::vector<SignDetection> SignTracker::update(const std::vector<SignDetection>& detections,
                                              int64_t frame_timestamp) {
    // Associate detections with existing tracks
    auto associations = associateDetectionsToTracks(detections);

    // Update existing tracks with associated detections
    updateExistingTracks(detections, associations, frame_timestamp);

    // Create new tracks for unassociated detections
    createNewTracks(detections, associations, frame_timestamp);

    // Remove stale tracks
    removeStaleTrackss(frame_timestamp);

    // Build result with updated track IDs
    std::vector<SignDetection> tracked_detections;
    tracked_detections.reserve(detections.size());

    for (size_t i = 0; i < detections.size(); ++i) {
        SignDetection tracked_detection = detections[i];

        // Find associated track ID from existing tracks
        bool found_existing = false;
        for (const auto& [det_idx, track_id] : associations) {
            if (det_idx == static_cast<int>(i) && track_id != -1) {
                tracked_detection.track_id = track_id;
                tracked_detection.confidence = smoothConfidence(tracks_[track_id], tracked_detection.confidence);
                found_existing = true;
                break;
            }
        }

        // If not found in associations, look for newly created tracks
        if (!found_existing) {
            // Find the newest track that matches this detection
            for (const auto& [track_id, track] : tracks_) {
                if (track.history.size() == 1 && // New track with single detection
                    track.last_detection.timestamp_ms == frame_timestamp) { // Created this frame

                    // Check if this detection matches (same position roughly)
                    float iou = calculateIoU(tracked_detection, track);
                    if (iou > 0.7f) { // High IoU means it's likely the same detection
                        tracked_detection.track_id = track_id;
                        tracked_detection.confidence = smoothConfidence(track, tracked_detection.confidence);
                        break;
                    }
                }
            }
        }

        tracked_detections.push_back(tracked_detection);
    }

    LOG_DEBUG_F("Tracking update: %zu detections, %zu active tracks",
                detections.size(), tracks_.size());

    return tracked_detections;
}

std::vector<TrackData> SignTracker::getActiveTracks() const {
    std::vector<TrackData> active_tracks;
    for (const auto& [track_id, track] : tracks_) {
        if (track.is_active) {
            active_tracks.push_back(track);
        }
    }
    return active_tracks;
}

size_t SignTracker::getActiveTrackCount() const {
    return std::count_if(tracks_.begin(), tracks_.end(),
                        [](const auto& pair) { return pair.second.is_active; });
}

void SignTracker::clearTracks() {
    tracks_.clear();
    next_track_id_ = 0;
    LOG_INFO("Cleared all tracks");
}

void SignTracker::updateConfig(const PipelineConfig& config) {
    config_ = config;
    LOG_DEBUG("Updated SignTracker configuration");
}

std::vector<std::pair<int, int>> SignTracker::associateDetectionsToTracks(
    const std::vector<SignDetection>& detections) {

    std::vector<std::pair<int, int>> associations;
    associations.reserve(detections.size());

    // Initialize associations with no match (-1)
    for (size_t i = 0; i < detections.size(); ++i) {
        associations.push_back({static_cast<int>(i), -1});
    }

    if (tracks_.empty()) {
        return associations;
    }

    // Create cost matrix for Hungarian algorithm (simplified greedy version)
    std::vector<std::vector<float>> cost_matrix(detections.size());
    for (size_t i = 0; i < detections.size(); ++i) {
        cost_matrix[i].resize(tracks_.size(), 1.0f); // 1.0 = no match
    }

    // Calculate IoU costs
    size_t track_idx = 0;
    std::vector<int> track_ids;
    for (const auto& [track_id, track] : tracks_) {
        if (!track.is_active) {
            track_idx++;
            continue;
        }

        track_ids.push_back(track_id);

        for (size_t det_idx = 0; det_idx < detections.size(); ++det_idx) {
            float iou = calculateIoU(detections[det_idx], track);
            cost_matrix[det_idx][track_idx] = 1.0f - iou; // Lower cost = better match
        }
        track_idx++;
    }

    // Simplified greedy assignment (for production, consider Hungarian algorithm)
    std::vector<bool> detection_assigned(detections.size(), false);
    std::vector<bool> track_assigned(track_ids.size(), false);

    for (int iter = 0; iter < std::min(detections.size(), track_ids.size()); ++iter) {
        float best_cost = 1.0f;
        int best_det = -1;
        int best_track_idx = -1;

        // Find best unassigned match
        for (size_t det_idx = 0; det_idx < detections.size(); ++det_idx) {
            if (detection_assigned[det_idx]) continue;

            for (size_t track_idx = 0; track_idx < track_ids.size(); ++track_idx) {
                if (track_assigned[track_idx]) continue;

                float cost = cost_matrix[det_idx][track_idx];
                if (cost < best_cost && (1.0f - cost) > config_.iou_threshold) {
                    best_cost = cost;
                    best_det = det_idx;
                    best_track_idx = track_idx;
                }
            }
        }

        if (best_det != -1 && best_track_idx != -1) {
            associations[best_det].second = track_ids[best_track_idx];
            detection_assigned[best_det] = true;
            track_assigned[best_track_idx] = true;
        } else {
            break; // No more valid matches
        }
    }

    return associations;
}

void SignTracker::createNewTracks(const std::vector<SignDetection>& detections,
                                 const std::vector<std::pair<int, int>>& associations,
                                 int64_t frame_timestamp) {
    for (const auto& [det_idx, track_id] : associations) {
        if (track_id == -1) { // Unassociated detection
            SignDetection detection_with_ts = detections[det_idx];
            detection_with_ts.timestamp_ms = frame_timestamp;
            detection_with_ts.track_id = next_track_id_;

            TrackData new_track(next_track_id_, detection_with_ts);
            tracks_[next_track_id_] = new_track;

            LOG_DEBUG_F("Created new track %d for detection at (%.1f, %.1f)",
                        next_track_id_,
                        geometry::calculateCenter(detection_with_ts.bbox).x,
                        geometry::calculateCenter(detection_with_ts.bbox).y);

            next_track_id_++;
        }
    }
}

void SignTracker::updateExistingTracks(const std::vector<SignDetection>& detections,
                                      const std::vector<std::pair<int, int>>& associations,
                                      int64_t frame_timestamp) {
    // Reset frame counters for all tracks
    for (auto& [track_id, track] : tracks_) {
        track.frames_since_last_detection++;
    }

    // Update associated tracks
    for (const auto& [det_idx, track_id] : associations) {
        if (track_id != -1) { // Associated detection
            auto& track = tracks_[track_id];

            SignDetection detection_with_ts = detections[det_idx];
            detection_with_ts.timestamp_ms = frame_timestamp;
            detection_with_ts.track_id = track_id;

            track.last_detection = detection_with_ts;
            track.frames_since_last_detection = 0;

            // Add to history (keep limited size)
            track.history.push_back(detection_with_ts);
            if (track.history.size() > MAX_TRACK_HISTORY_SIZE) {
                track.history.erase(track.history.begin());
            }

            LOG_DEBUG_F("Updated track %d with new detection (confidence: %.2f)",
                        track_id, detection_with_ts.confidence);
        }
    }
}

void SignTracker::removeStaleTrackss(int64_t frame_timestamp) {
    auto it = tracks_.begin();
    while (it != tracks_.end()) {
        auto& track = it->second;

        if (track.frames_since_last_detection > config_.max_frames_to_track) {
            LOG_DEBUG_F("Removing stale track %d (missing for %d frames)",
                        track.track_id, track.frames_since_last_detection);
            it = tracks_.erase(it);
        } else {
            ++it;
        }
    }
}

float SignTracker::calculateIoU(const SignDetection& detection, const TrackData& track) {
    cv::Rect predicted_bbox = predictTrackPosition(track);
    return geometry::calculateIoU(detection.bbox, predicted_bbox);
}

cv::Rect SignTracker::predictTrackPosition(const TrackData& track) {
    // For simple tracking, just return the last known position
    // In more advanced implementations, you could use velocity prediction
    if (track.history.size() >= MIN_DETECTIONS_FOR_VELOCITY) {
        cv::Point2f velocity = calculateTrackVelocity(track);

        cv::Rect last_bbox = track.last_detection.bbox;
        cv::Rect predicted_bbox(
            last_bbox.x + static_cast<int>(velocity.x),
            last_bbox.y + static_cast<int>(velocity.y),
            last_bbox.width,
            last_bbox.height
        );

        return predicted_bbox;
    }

    return track.last_detection.bbox;
}

cv::Point2f SignTracker::calculateTrackVelocity(const TrackData& track) {
    if (track.history.size() < 2) {
        return cv::Point2f(0, 0);
    }

    // Calculate average velocity over recent history
    cv::Point2f total_velocity(0, 0);
    int velocity_samples = 0;

    for (size_t i = 1; i < track.history.size() && i < 5; ++i) { // Use last 5 frames
        cv::Point2f pos_curr = geometry::calculateCenter(track.history[i].bbox);
        cv::Point2f pos_prev = geometry::calculateCenter(track.history[i-1].bbox);

        cv::Point2f velocity = pos_curr - pos_prev;
        total_velocity += velocity;
        velocity_samples++;
    }

    if (velocity_samples > 0) {
        return total_velocity / static_cast<float>(velocity_samples);
    }

    return cv::Point2f(0, 0);
}

float SignTracker::smoothConfidence(const TrackData& track, float new_confidence) {
    if (track.history.empty()) {
        return new_confidence;
    }

    // Calculate exponential moving average of confidence
    const float alpha = 0.3f; // Smoothing factor
    float historical_confidence = 0.0f;
    float weight_sum = 0.0f;

    // Weight recent detections more heavily
    for (size_t i = 0; i < std::min(track.history.size(), size_t(5)); ++i) {
        float weight = std::exp(-static_cast<float>(i) * 0.3f);
        size_t idx = track.history.size() - 1 - i;
        historical_confidence += track.history[idx].confidence * weight;
        weight_sum += weight;
    }

    if (weight_sum > 0) {
        historical_confidence /= weight_sum;
        return alpha * new_confidence + (1.0f - alpha) * historical_confidence;
    }

    return new_confidence;
}

} // namespace traffic_sign_recognition