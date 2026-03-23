#include "TrafficSignPipeline.hpp"
#include <filesystem>
#include <chrono>
#include <algorithm>

namespace traffic_sign_recognition {

TrafficSignPipeline::TrafficSignPipeline(const PipelineConfig& config) : config_(config) {
    LOG_INFO("Initializing TrafficSignPipeline");
}

bool TrafficSignPipeline::initialize() {
    LOG_INFO("Initializing pipeline components...");

    try {
        // Initialize components
        detector_ = std::make_unique<SignDetector>(config_);
        classifier_ = std::make_unique<SignClassifier>(config_);
        tracker_ = std::make_unique<SignTracker>(config_);
        temporal_filter_ = std::make_unique<TemporalFilter>(config_);
        json_writer_ = std::make_unique<JsonWriter>();

        // Initialize classifier (load models if needed)
        if (!classifier_->initialize()) {
            LOG_ERROR("Failed to initialize classifier");
            return false;
        }

        // Setup debug directory if needed
        if (config_.debug_mode && config_.save_debug_images) {
            debug_dir_ = config_.debug_output_dir;
            if (!ensureOutputDirectory(debug_dir_)) {
                LOG_WARNING_F("Failed to create debug directory: %s", debug_dir_.c_str());
            }
        }

        // Initialize statistics
        stats_ = Statistics{};
        stats_.start_time_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();

        initialized_ = true;
        LOG_INFO("Pipeline initialized successfully");
        return true;

    } catch (const std::exception& e) {
        LOG_ERROR_F("Failed to initialize pipeline: %s", e.what());
        return false;
    }
}

bool TrafficSignPipeline::processVideo(const std::string& input_path,
                                      const std::string& output_path) {
    if (!initialized_) {
        LOG_ERROR("Pipeline not initialized");
        return false;
    }

    if (!validateInputPath(input_path)) {
        return false;
    }

    LOG_INFO_F("Processing video: %s", input_path.c_str());

    cv::VideoCapture cap(input_path);
    if (!cap.isOpened()) {
        LOG_ERROR_F("Failed to open video: %s", input_path.c_str());
        return false;
    }

    // Get video properties
    int frame_width = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    int frame_height = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    double fps = cap.get(cv::CAP_PROP_FPS);
    int total_frames = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_COUNT));

    LOG_INFO_F("Video properties: %dx%d @ %.1f fps, %d frames",
               frame_width, frame_height, fps, total_frames);

    // Set video metadata for JSON output
    json_writer_->setVideoMetadata(frame_width, frame_height, fps, total_frames,
                                  std::filesystem::path(input_path).filename().string());

    // Initialize video writer if output is requested
    if (config_.enable_video_overlay && !output_path.empty()) {
        if (!ensureOutputDirectory(std::filesystem::path(output_path).parent_path())) {
            LOG_WARNING("Cannot create output directory for video");
        } else {
            video_writer_ = std::make_unique<cv::VideoWriter>(
                output_path,
                cv::VideoWriter::fourcc('M', 'P', '4', 'V'),
                fps,
                cv::Size(frame_width, frame_height)
            );

            if (!video_writer_->isOpened()) {
                LOG_WARNING_F("Failed to open video writer: %s", output_path.c_str());
                video_writer_.reset();
            } else {
                LOG_INFO_F("Writing output video to: %s", output_path.c_str());
            }
        }
    }

    // Process frames
    cv::Mat frame;
    int frame_number = 0;

    while (cap.read(frame)) {
        if (frame.empty()) break;

        auto frame_start = std::chrono::high_resolution_clock::now();

        // Calculate frame timestamp
        int64_t timestamp_ms = static_cast<int64_t>((frame_number * 1000.0) / fps);

        // Process frame
        auto detections = processFrame(frame, frame_number, timestamp_ms);

        // Add frame metadata to JSON
        if (config_.enable_json_logging) {
            json_writer_->addFrameMetadata(frame_number, timestamp_ms,
                                          frame.cols, frame.rows);

            // Add detections to JSON
            for (const auto& detection : detections) {
                json_writer_->addDetection(detection, frame_number);
            }
        }

        // Draw overlays and write video frame
        if (config_.enable_video_overlay) {
            cv::Mat display_frame = frame.clone();
            drawDetections(display_frame, detections);

            if (video_writer_) {
                video_writer_->write(display_frame);
            }
        }

        // Update statistics
        auto frame_end = std::chrono::high_resolution_clock::now();
        auto frame_duration = std::chrono::duration_cast<std::chrono::milliseconds>(frame_end - frame_start);
        updateStatistics(frame_duration.count(), detections.size());

        frame_number++;

        // Log progress
        if (frame_number % 30 == 0) { // Every 30 frames
            LOG_INFO_F("Processed %d/%d frames (%.1f%%)",
                       frame_number, total_frames,
                       100.0 * frame_number / total_frames);
        }
    }

    cap.release();
    if (video_writer_) {
        video_writer_->release();
    }

    LOG_INFO_F("Finished processing video: %d frames", frame_number);
    return true;
}

std::vector<SignDetection> TrafficSignPipeline::processFrame(const cv::Mat& frame,
                                                           int frame_number,
                                                           int64_t timestamp_ms) {
    if (frame.empty()) {
        return {};
    }

    std::vector<SignDetection> final_detections;

    try {
        // 1. Detect candidates
        auto candidates = detector_->detectCandidates(frame);

        // 2. Classify each candidate
        std::vector<SignDetection> classifications;
        for (const auto& candidate : candidates) {
            auto detection = classifier_->classify(frame, candidate);
            detection.timestamp_ms = timestamp_ms;
            classifications.push_back(detection);
        }

        // 3. Track detections across frames
        auto tracked_detections = tracker_->update(classifications, timestamp_ms);

        // 4. Apply temporal filtering for stable results
        final_detections = temporal_filter_->filter(tracked_detections, timestamp_ms);

        // 5. Save debug information if enabled
        if (config_.debug_mode && config_.save_debug_images) {
            saveDebugInfo(frame, candidates, classifications, final_detections, frame_number);
        }

        // Update frame count
        frame_count_++;
        total_processed_frames_++;

    } catch (const std::exception& e) {
        LOG_ERROR_F("Error processing frame %d: %s", frame_number, e.what());
    }

    return final_detections;
}

bool TrafficSignPipeline::processImageDirectory(const std::string& input_dir,
                                               const std::string& output_dir) {
    if (!initialized_) {
        LOG_ERROR("Pipeline not initialized");
        return false;
    }

    if (!validateInputPath(input_dir)) {
        return false;
    }

    LOG_INFO_F("Processing image directory: %s", input_dir.c_str());

    namespace fs = std::filesystem;
    std::vector<std::string> image_files;

    // Find all image files
    for (const auto& entry : fs::directory_iterator(input_dir)) {
        if (entry.is_regular_file()) {
            std::string path = entry.path().string();
            std::string ext = entry.path().extension().string();
            std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);

            if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp" || ext == ".tiff") {
                image_files.push_back(path);
            }
        }
    }

    std::sort(image_files.begin(), image_files.end());
    LOG_INFO_F("Found %zu image files", image_files.size());

    if (image_files.empty()) {
        LOG_WARNING("No image files found in directory");
        return false;
    }

    // Create output directory if needed
    if (!output_dir.empty() && !ensureOutputDirectory(output_dir)) {
        LOG_ERROR_F("Failed to create output directory: %s", output_dir.c_str());
        return false;
    }

    // Process each image
    for (size_t i = 0; i < image_files.size(); ++i) {
        const std::string& image_path = image_files[i];

        cv::Mat image = cv::imread(image_path);
        if (image.empty()) {
            LOG_WARNING_F("Failed to load image: %s", image_path.c_str());
            continue;
        }

        auto frame_start = std::chrono::high_resolution_clock::now();

        // Process image as a frame
        int64_t timestamp_ms = i * 100; // Assume 100ms between images
        auto detections = processFrame(image, static_cast<int>(i), timestamp_ms);

        // Add to JSON output
        if (config_.enable_json_logging) {
            json_writer_->addFrameMetadata(static_cast<int>(i), timestamp_ms, image.cols, image.rows);

            for (const auto& detection : detections) {
                json_writer_->addDetection(detection, static_cast<int>(i));
            }
        }

        // Save output image if requested
        if (!output_dir.empty()) {
            cv::Mat output_image = image.clone();
            drawDetections(output_image, detections);

            fs::path output_path = fs::path(output_dir) / fs::path(image_path).filename();
            cv::imwrite(output_path.string(), output_image);
        }

        // Update statistics
        auto frame_end = std::chrono::high_resolution_clock::now();
        auto frame_duration = std::chrono::duration_cast<std::chrono::milliseconds>(frame_end - frame_start);
        updateStatistics(frame_duration.count(), detections.size());

        if ((i + 1) % 10 == 0) {
            LOG_INFO_F("Processed %zu/%zu images", i + 1, image_files.size());
        }
    }

    LOG_INFO_F("Finished processing %zu images", image_files.size());
    return true;
}

bool TrafficSignPipeline::finalize() {
    if (!initialized_) {
        return false;
    }

    LOG_INFO("Finalizing pipeline...");

    // Update end time
    stats_.end_time_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();

    // Save JSON output if enabled
    if (config_.enable_json_logging) {
        if (config_.output_json_path.empty()) {
            LOG_WARNING("JSON output enabled but no output path specified");
        } else {
            if (!json_writer_->saveToFile(config_.output_json_path)) {
                LOG_ERROR("Failed to save JSON output");
                return false;
            }
        }
    }

    LOG_INFO("Pipeline finalized successfully");
    return true;
}

void TrafficSignPipeline::updateConfig(const PipelineConfig& config) {
    config_ = config;

    // Update all components
    if (detector_) detector_->updateConfig(config);
    if (classifier_) classifier_->updateConfig(config);
    if (tracker_) tracker_->updateConfig(config);
    if (temporal_filter_) temporal_filter_->updateConfig(config);

    LOG_DEBUG("Updated pipeline configuration");
}

std::string TrafficSignPipeline::getStatistics() const {
    nlohmann::json stats_json;

    stats_json["processing_time_ms"] = stats_.total_processing_time_ms;
    stats_json["total_frames"] = total_processed_frames_;
    stats_json["avg_frame_time_ms"] = stats_.avg_frame_time_ms;
    stats_json["total_detections"] = stats_.total_detections;
    stats_json["fps"] = total_processed_frames_ > 0 ?
        (1000.0 * total_processed_frames_) / stats_.total_processing_time_ms : 0.0;

    stats_json["label_distribution"] = stats_.label_counts;
    stats_json["tracks_created"] = stats_.total_tracks_created;

    if (tracker_) {
        stats_json["active_tracks"] = tracker_->getActiveTrackCount();
    }

    if (stats_.end_time_ms > stats_.start_time_ms) {
        stats_json["total_duration_ms"] = stats_.end_time_ms - stats_.start_time_ms;
    }

    return stats_json.dump(2);
}

void TrafficSignPipeline::setDebugMode(bool enable) {
    debug_mode_ = enable;
    config_.debug_mode = enable;
    updateConfig(config_);

    LOG_INFO_F("Debug mode %s", enable ? "enabled" : "disabled");
}

void TrafficSignPipeline::drawDetections(cv::Mat& frame, const std::vector<SignDetection>& detections) {
    for (const auto& detection : detections) {
        drawSingleDetection(frame, detection);
    }

    // Draw frame info
    std::string frame_info = cv::format("Frame: %d, Detections: %zu",
                                       frame_count_, detections.size());
    cv::putText(frame, frame_info, cv::Point(10, 30),
               cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 255, 255), 2);
}

void TrafficSignPipeline::drawSingleDetection(cv::Mat& frame, const SignDetection& detection) {
    cv::Scalar color = getLabelColor(detection.label);

    // Draw bounding box
    cv::rectangle(frame, detection.bbox, color, 2);

    // Prepare label text
    std::string label_text = cv::format("%s %.2f", detection.label.c_str(), detection.confidence);
    if (detection.track_id >= 0) {
        label_text += cv::format(" #%d", detection.track_id);
    }

    // Calculate text position and background
    int baseline = 0;
    cv::Size text_size = cv::getTextSize(label_text, cv::FONT_HERSHEY_SIMPLEX, 0.6, 1, &baseline);
    cv::Point text_origin(detection.bbox.x, detection.bbox.y - 10);

    // Ensure text is within frame bounds
    if (text_origin.y < text_size.height) {
        text_origin.y = detection.bbox.y + detection.bbox.height + text_size.height;
    }

    // Draw text background
    cv::Rect text_bg(text_origin.x, text_origin.y - text_size.height,
                    text_size.width, text_size.height + baseline);
    cv::rectangle(frame, text_bg, color, cv::FILLED);

    // Draw text
    cv::putText(frame, label_text, text_origin,
               cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 1);

    // Draw center point
    cv::Point2f center = geometry::calculateCenter(detection.bbox);
    cv::circle(frame, cv::Point(static_cast<int>(center.x), static_cast<int>(center.y)), 3, color, -1);
}

cv::Scalar TrafficSignPipeline::getLabelColor(const std::string& label) {
    // BGR colors
    if (label == "Stop") return cv::Scalar(0, 0, 255);        // Red
    if (label == "Yield") return cv::Scalar(0, 165, 255);     // Orange
    if (label == "SpeedLimit") return cv::Scalar(255, 0, 0);  // Blue
    if (label == "Other") return cv::Scalar(0, 255, 0);       // Green
    return cv::Scalar(128, 128, 128);                         // Gray for unknown
}

void TrafficSignPipeline::saveDebugInfo(const cv::Mat& frame,
                                       const std::vector<cv::Rect>& candidates,
                                       const std::vector<SignDetection>& classifications,
                                       const std::vector<SignDetection>& final_detections,
                                       int frame_number) {
    if (debug_dir_.empty()) return;

    try {
        std::string frame_dir = debug_dir_ + "/frame_" + std::to_string(frame_number);
        std::filesystem::create_directories(frame_dir);

        // Save original frame
        cv::imwrite(frame_dir + "/original.jpg", frame);

        // Save candidates overlay
        cv::Mat candidates_frame = frame.clone();
        for (const auto& candidate : candidates) {
            cv::rectangle(candidates_frame, candidate, cv::Scalar(0, 255, 255), 2); // Yellow
        }
        cv::imwrite(frame_dir + "/candidates.jpg", candidates_frame);

        // Save classifications overlay
        cv::Mat classifications_frame = frame.clone();
        for (const auto& detection : classifications) {
            cv::Scalar color = getLabelColor(detection.label);
            cv::rectangle(classifications_frame, detection.bbox, color, 2);
            cv::putText(classifications_frame,
                       cv::format("%s %.2f", detection.label.c_str(), detection.confidence),
                       cv::Point(detection.bbox.x, detection.bbox.y - 5),
                       cv::FONT_HERSHEY_SIMPLEX, 0.5, color, 1);
        }
        cv::imwrite(frame_dir + "/classifications.jpg", classifications_frame);

        // Save final detections overlay
        cv::Mat final_frame = frame.clone();
        drawDetections(final_frame, final_detections);
        cv::imwrite(frame_dir + "/final.jpg", final_frame);

    } catch (const std::exception& e) {
        LOG_WARNING_F("Failed to save debug info: %s", e.what());
    }
}

void TrafficSignPipeline::updateStatistics(double frame_processing_time_ms, int detection_count) {
    stats_.total_processing_time_ms += frame_processing_time_ms;
    stats_.total_detections += detection_count;

    if (total_processed_frames_ > 0) {
        stats_.avg_frame_time_ms = stats_.total_processing_time_ms / total_processed_frames_;
    }

    // Update label counts (would need to track labels separately for this to work)
    // For now, this is left empty as the detailed implementation would require
    // passing label information to this method
}

bool TrafficSignPipeline::validateInputPath(const std::string& input_path) {
    if (!std::filesystem::exists(input_path)) {
        LOG_ERROR_F("Input path does not exist: %s", input_path.c_str());
        return false;
    }

    return true;
}

bool TrafficSignPipeline::ensureOutputDirectory(const std::string& output_path) {
    try {
        std::filesystem::create_directories(output_path);
        return true;
    } catch (const std::exception& e) {
        LOG_ERROR_F("Failed to create directory %s: %s", output_path.c_str(), e.what());
        return false;
    }
}

} // namespace traffic_sign_recognition