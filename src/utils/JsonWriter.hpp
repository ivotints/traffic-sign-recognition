#pragma once

#include "Geometry.hpp"
#include <nlohmann/json.hpp>
#include <vector>
#include <string>

namespace traffic_sign_recognition {

/**
 * @brief JSON writer for exporting detection results
 */
class JsonWriter {
public:
    JsonWriter() = default;
    ~JsonWriter() = default;

    /**
     * @brief Add a detection result to the buffer
     * @param detection The detection to add
     * @param frame_number Current frame number
     */
    void addDetection(const SignDetection& detection, int frame_number);

    /**
     * @brief Add frame metadata
     * @param frame_number Frame number
     * @param timestamp_ms Frame timestamp in milliseconds
     * @param width Frame width
     * @param height Frame height
     */
    void addFrameMetadata(int frame_number, int64_t timestamp_ms, int width, int height);

    /**
     * @brief Save all collected data to JSON file
     * @param filename Output filename
     * @return true if successful, false otherwise
     */
    bool saveToFile(const std::string& filename) const;

    /**
     * @brief Get JSON string representation
     * @return JSON string
     */
    std::string toJsonString() const;

    /**
     * @brief Clear all collected data
     */
    void clear();

    /**
     * @brief Set video metadata
     * @param width Video width
     * @param height Video height
     * @param fps Frames per second
     * @param total_frames Total number of frames
     * @param input_filename Input video filename
     */
    void setVideoMetadata(int width, int height, double fps,
                         int total_frames, const std::string& input_filename);

private:
    nlohmann::json data_;
    std::vector<nlohmann::json> detections_;
    std::vector<nlohmann::json> frames_;
};

} // namespace traffic_sign_recognition