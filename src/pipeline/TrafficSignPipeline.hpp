#pragma once

#include "../utils/Geometry.hpp"
#include "../utils/Logger.hpp"
#include "../utils/JsonWriter.hpp"
#include "../detector/SignDetector.hpp"
#include "../classifier/SignClassifier.hpp"
#include "../tracking/SignTracker.hpp"
#include "../postprocess/TemporalFilter.hpp"
#include <opencv2/opencv.hpp>
#include <memory>
#include <string>

namespace traffic_sign_recognition {

/**
 * @brief Main pipeline for traffic sign recognition
 */
class TrafficSignPipeline {
public:
    explicit TrafficSignPipeline(const PipelineConfig& config);
    ~TrafficSignPipeline() = default;

    /**
     * @brief Initialize the pipeline (load models, setup components)
     * @return true if initialization successful, false otherwise
     */
    bool initialize();

    /**
     * @brief Process a single video file
     * @param input_path Path to input video file
     * @param output_path Path to output video file (empty to skip video output)
     * @return true if processing successful, false otherwise
     */
    bool processVideo(const std::string& input_path,
                     const std::string& output_path = "");

    /**
     * @brief Process a single frame
     * @param frame Input frame
     * @param frame_number Frame number (for tracking)
     * @param timestamp_ms Frame timestamp
     * @return Vector of final detections after full pipeline
     */
    std::vector<SignDetection> processFrame(const cv::Mat& frame,
                                          int frame_number,
                                          int64_t timestamp_ms);

    /**
     * @brief Process a directory of images
     * @param input_dir Directory containing input images
     * @param output_dir Directory for output images (empty to skip)
     * @return true if processing successful, false otherwise
     */
    bool processImageDirectory(const std::string& input_dir,
                              const std::string& output_dir = "");

    /**
     * @brief Finalize processing and save results
     * @return true if finalization successful, false otherwise
     */
    bool finalize();

    /**
     * @brief Update pipeline configuration
     * @param config New configuration
     */
    void updateConfig(const PipelineConfig& config);

    /**
     * @brief Get processing statistics
     * @return Statistics as JSON string
     */
    std::string getStatistics() const;

    /**
     * @brief Enable/disable debug mode
     * @param enable Debug mode flag
     */
    void setDebugMode(bool enable);

    /**
     * @brief Get current configuration
     * @return Current pipeline configuration
     */
    const PipelineConfig& getConfig() const { return config_; }

private:
    /**
     * @brief Draw detection overlays on frame
     * @param frame Frame to draw on
     * @param detections Detections to visualize
     */
    void drawDetections(cv::Mat& frame, const std::vector<SignDetection>& detections);

    /**
     * @brief Draw single detection on frame
     * @param frame Frame to draw on
     * @param detection Detection to draw
     */
    void drawSingleDetection(cv::Mat& frame, const SignDetection& detection);

    /**
     * @brief Get color for specific sign label
     * @param label Sign label
     * @return BGR color for visualization
     */
    cv::Scalar getLabelColor(const std::string& label);

    /**
     * @brief Save debug information for current frame
     * @param frame Original frame
     * @param candidates Detected candidates
     * @param classifications Raw classifications
     * @param final_detections Final tracked and filtered detections
     * @param frame_number Frame number
     */
    void saveDebugInfo(const cv::Mat& frame,
                      const std::vector<cv::Rect>& candidates,
                      const std::vector<SignDetection>& classifications,
                      const std::vector<SignDetection>& final_detections,
                      int frame_number);

    /**
     * @brief Update processing statistics
     * @param frame_processing_time_ms Time taken for frame processing
     * @param detection_count Number of detections in frame
     */
    void updateStatistics(double frame_processing_time_ms, int detection_count);

    /**
     * @brief Check if input video/image paths are valid
     * @param input_path Input path to validate
     * @return true if path is valid and accessible
     */
    bool validateInputPath(const std::string& input_path);

    /**
     * @brief Create output directory if it doesn't exist
     * @param output_path Output path to create
     * @return true if directory exists or was created successfully
     */
    bool ensureOutputDirectory(const std::string& output_path);

    PipelineConfig config_;

    // Pipeline components
    std::unique_ptr<SignDetector> detector_;
    std::unique_ptr<SignClassifier> classifier_;
    std::unique_ptr<SignTracker> tracker_;
    std::unique_ptr<TemporalFilter> temporal_filter_;
    std::unique_ptr<JsonWriter> json_writer_;

    // Processing state
    bool initialized_ = false;
    bool debug_mode_ = false;
    int frame_count_ = 0;
    int total_processed_frames_ = 0;

    // Statistics
    struct Statistics {
        double total_processing_time_ms = 0.0;
        double avg_frame_time_ms = 0.0;
        int total_detections = 0;
        int total_tracks_created = 0;
        std::unordered_map<std::string, int> label_counts;
        int64_t start_time_ms = 0;
        int64_t end_time_ms = 0;
    } stats_;

    // Debug output paths
    std::string debug_dir_;

    // Video writer for output
    std::unique_ptr<cv::VideoWriter> video_writer_;
};

} // namespace traffic_sign_recognition