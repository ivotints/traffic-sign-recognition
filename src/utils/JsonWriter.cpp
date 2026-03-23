#include "JsonWriter.hpp"
#include "Logger.hpp"
#include <fstream>
#include <iomanip>
#include <numeric>
#include <algorithm>
#include <chrono>

namespace traffic_sign_recognition {

void JsonWriter::addDetection(const SignDetection& detection, int frame_number) {
    nlohmann::json detection_json;

    detection_json["frame_number"] = frame_number;
    detection_json["timestamp_ms"] = detection.timestamp_ms;
    detection_json["track_id"] = detection.track_id;
    detection_json["label"] = detection.label;
    detection_json["confidence"] = detection.confidence;

    detection_json["bbox"] = {
        {"x", detection.bbox.x},
        {"y", detection.bbox.y},
        {"width", detection.bbox.width},
        {"height", detection.bbox.height}
    };

    detection_json["center"] = {
        {"x", detection.bbox.x + detection.bbox.width / 2},
        {"y", detection.bbox.y + detection.bbox.height / 2}
    };

    detection_json["area"] = detection.bbox.width * detection.bbox.height;

    detections_.push_back(detection_json);
}

void JsonWriter::addFrameMetadata(int frame_number, int64_t timestamp_ms, int width, int height) {
    nlohmann::json frame_json;

    frame_json["frame_number"] = frame_number;
    frame_json["timestamp_ms"] = timestamp_ms;
    frame_json["width"] = width;
    frame_json["height"] = height;

    frames_.push_back(frame_json);
}

bool JsonWriter::saveToFile(const std::string& filename) const {
    try {
        nlohmann::json output = data_;

        output["detections"] = detections_;
        output["frames"] = frames_;

        // Add summary statistics
        nlohmann::json summary;
        summary["total_detections"] = detections_.size();
        summary["total_frames"] = frames_.size();
        summary["detection_rate"] = frames_.empty() ? 0.0 :
            static_cast<double>(detections_.size()) / frames_.size();

        // Count detections by label
        std::map<std::string, int> label_counts;
        for (const auto& detection : detections_) {
            std::string label = detection["label"];
            label_counts[label]++;
        }
        summary["label_counts"] = label_counts;

        // Calculate confidence statistics
        if (!detections_.empty()) {
            std::vector<float> confidences;
            for (const auto& detection : detections_) {
                confidences.push_back(detection["confidence"]);
            }

            std::sort(confidences.begin(), confidences.end());
            float min_conf = confidences.front();
            float max_conf = confidences.back();
            float median_conf = confidences[confidences.size() / 2];
            float avg_conf = std::accumulate(confidences.begin(), confidences.end(), 0.0f) / confidences.size();

            summary["confidence_stats"] = {
                {"min", min_conf},
                {"max", max_conf},
                {"median", median_conf},
                {"average", avg_conf}
            };
        }

        output["summary"] = summary;

        // Write to file with nice formatting
        std::ofstream file(filename);
        if (!file.is_open()) {
            LOG_ERROR_F("Failed to open file for writing: %s", filename.c_str());
            return false;
        }

        file << std::setw(2) << output << std::endl;
        file.close();

        LOG_INFO_F("Successfully saved detections to %s", filename.c_str());
        return true;

    } catch (const std::exception& e) {
        LOG_ERROR_F("Failed to save JSON file: %s", e.what());
        return false;
    }
}

std::string JsonWriter::toJsonString() const {
    try {
        nlohmann::json output = data_;
        output["detections"] = detections_;
        output["frames"] = frames_;
        return output.dump(2);
    } catch (const std::exception& e) {
        LOG_ERROR_F("Failed to create JSON string: %s", e.what());
        return "{}";
    }
}

void JsonWriter::clear() {
    data_.clear();
    detections_.clear();
    frames_.clear();
}

void JsonWriter::setVideoMetadata(int width, int height, double fps,
                                 int total_frames, const std::string& input_filename) {
    data_["metadata"] = {
        {"input_filename", input_filename},
        {"video_width", width},
        {"video_height", height},
        {"fps", fps},
        {"total_frames", total_frames},
        {"creation_timestamp", std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count()}
    };

    LOG_INFO_F("Set video metadata: %dx%d @ %.1f fps, %d frames",
               width, height, fps, total_frames);
}

} // namespace traffic_sign_recognition