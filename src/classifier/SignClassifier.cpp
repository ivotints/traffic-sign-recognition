#include "SignClassifier.hpp"
#include "../utils/Logger.hpp"
#include "../utils/Geometry.hpp"
#include <filesystem>
#include <algorithm>

namespace traffic_sign_recognition {

SignClassifier::SignClassifier(const PipelineConfig& config) : config_(config) {
    LOG_INFO("Initializing SignClassifier");
}

bool SignClassifier::initialize() {
    LOG_INFO("Initializing SignClassifier...");

    // Try to load neural network model if path is provided
    if (!config_.model_path.empty()) {
        if (std::filesystem::exists(config_.model_path)) {
            try {
                net_ = cv::dnn::readNetFromONNX(config_.model_path);
                if (net_.empty()) {
                    LOG_WARNING_F("Failed to load ONNX model from: %s", config_.model_path.c_str());
                    model_loaded_ = false;
                } else {
                    model_loaded_ = true;
                    LOG_INFO_F("Successfully loaded ONNX model: %s", config_.model_path.c_str());

                    // Set computation backend (prefer CUDA if available)
                    if (cv::cuda::getCudaEnabledDeviceCount() > 0) {
                        net_.setPreferableBackend(cv::dnn::DNN_BACKEND_CUDA);
                        net_.setPreferableTarget(cv::dnn::DNN_TARGET_CUDA);
                        LOG_INFO("Using CUDA backend for neural network");
                    } else {
                        net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
                        net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
                        LOG_INFO("Using CPU backend for neural network");
                    }
                }
            } catch (const cv::Exception& e) {
                LOG_ERROR_F("Failed to load ONNX model: %s", e.what());
                model_loaded_ = false;
            }
        } else {
            LOG_WARNING_F("Model file not found: %s", config_.model_path.c_str());
            model_loaded_ = false;
        }
    } else {
        LOG_INFO("No model path provided, using traditional computer vision methods");
        model_loaded_ = false;
    }

    if (!model_loaded_) {
        LOG_INFO("Using traditional computer vision classification methods");
    }

    return true;
}

SignDetection SignClassifier::classify(const cv::Mat& frame, const cv::Rect& roi) {
    // Ensure ROI is within frame bounds
    cv::Rect safe_roi = roi & cv::Rect(0, 0, frame.cols, frame.rows);
    if (safe_roi.width <= 0 || safe_roi.height <= 0) {
        LOG_WARNING("Invalid ROI for classification");
        return SignDetection(roi, "Other", 0.0f);
    }

    cv::Mat roi_image = frame(safe_roi);

    SignDetection result;
    if (model_loaded_) {
        result = classifyWithModel(roi_image);
    } else {
        result = classifyTraditional(roi_image);
    }

    // Update bbox to the actual ROI used
    result.bbox = safe_roi;

    return result;
}

void SignClassifier::updateConfig(const PipelineConfig& config) {
    config_ = config;
    LOG_DEBUG("Updated SignClassifier configuration");
}

SignDetection SignClassifier::classifyTraditional(const cv::Mat& roi_image) {
    std::vector<std::pair<std::string, float>> class_confidences;

    // Test for different sign types
    float stop_confidence = detectStopSign(roi_image);
    float yield_confidence = detectYieldSign(roi_image);
    float speed_confidence = detectSpeedLimitSign(roi_image);

    class_confidences.push_back({"Stop", stop_confidence});
    class_confidences.push_back({"Yield", yield_confidence});
    class_confidences.push_back({"SpeedLimit", speed_confidence});

    // Find the class with highest confidence
    auto best_class = std::max_element(class_confidences.begin(), class_confidences.end(),
        [](const auto& a, const auto& b) { return a.second < b.second; });

    std::string label = "Other";
    float confidence = 0.0f;

    if (best_class != class_confidences.end() && best_class->second > config_.classification_threshold) {
        label = best_class->first;
        confidence = best_class->second;
    } else {
        // If no specific class is confident enough, classify as "Other"
        label = "Other";
        confidence = std::max({stop_confidence, yield_confidence, speed_confidence}) * 0.5f; // Reduced confidence for "Other"
    }

    LOG_DEBUG_F("Traditional classification: %s (%.2f) - Stop: %.2f, Yield: %.2f, Speed: %.2f",
                label.c_str(), confidence, stop_confidence, yield_confidence, speed_confidence);

    return SignDetection(cv::Rect(), label, confidence);
}

SignDetection SignClassifier::classifyWithModel(const cv::Mat& roi_image) {
    try {
        cv::Mat blob = preprocessForModel(roi_image);
        net_.setInput(blob);

        cv::Mat output = net_.forward();
        auto [label, confidence] = postprocessModelOutput(output);

        LOG_DEBUG_F("Neural network classification: %s (%.2f)", label.c_str(), confidence);

        return SignDetection(cv::Rect(), label, confidence);
    } catch (const cv::Exception& e) {
        LOG_ERROR_F("Neural network classification failed: %s", e.what());
        // Fallback to traditional method
        return classifyTraditional(roi_image);
    }
}

float SignClassifier::detectStopSign(const cv::Mat& roi_image) {
    float shape_score = 0.0f;
    float color_score = 0.0f;

    // Shape analysis - Stop signs are octagonal
    cv::Mat gray;
    cv::cvtColor(roi_image, gray, cv::COLOR_BGR2GRAY);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(gray, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    if (!contours.empty()) {
        // Find the largest contour
        auto largest_contour = std::max_element(contours.begin(), contours.end(),
            [](const auto& a, const auto& b) { return cv::contourArea(a) < cv::contourArea(b); });

        if (largest_contour != contours.end()) {
            shape_score = analyzeShapeFromContour(*largest_contour, 8); // Octagon has 8 sides
        }
    }

    // Color analysis - Stop signs are predominantly red
    color_score = analyzeColor(roi_image, thresholds_.stop_red_hsv, thresholds_.color_tolerance);

    // Combine scores (shape is more important for stop signs)
    float final_score = shape_score * 0.7f + color_score * 0.3f;

    return final_score;
}

float SignClassifier::detectYieldSign(const cv::Mat& roi_image) {
    float shape_score = 0.0f;
    float color_score = 0.0f;

    // Shape analysis - Yield signs are triangular
    cv::Mat gray;
    cv::cvtColor(roi_image, gray, cv::COLOR_BGR2GRAY);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(gray, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    if (!contours.empty()) {
        auto largest_contour = std::max_element(contours.begin(), contours.end(),
            [](const auto& a, const auto& b) { return cv::contourArea(a) < cv::contourArea(b); });

        if (largest_contour != contours.end()) {
            shape_score = analyzeShapeFromContour(*largest_contour, 3); // Triangle has 3 sides
        }
    }

    // Color analysis - Yield signs have red borders
    color_score = analyzeColor(roi_image, thresholds_.yield_red_hsv, thresholds_.color_tolerance);

    // Combine scores (shape is very important for yield signs)
    float final_score = shape_score * 0.8f + color_score * 0.2f;

    return final_score;
}

float SignClassifier::detectSpeedLimitSign(const cv::Mat& roi_image) {
    float shape_score = 0.0f;
    float color_score = 0.0f;

    // Shape analysis - Speed limit signs are typically circular or rectangular
    cv::Mat gray;
    cv::cvtColor(roi_image, gray, cv::COLOR_BGR2GRAY);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(gray, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    if (!contours.empty()) {
        auto largest_contour = std::max_element(contours.begin(), contours.end(),
            [](const auto& a, const auto& b) { return cv::contourArea(a) < cv::contourArea(b); });

        if (largest_contour != contours.end()) {
            // Check for circular shape
            float circularity = geometry::calculateCircularity(*largest_contour);
            // Check for rectangular shape (4 sides)
            float rect_score = analyzeShapeFromContour(*largest_contour, 4);

            shape_score = std::max(circularity, rect_score);
        }
    }

    // Color analysis - Speed limit signs often have white background
    color_score = analyzeColor(roi_image, thresholds_.speed_white_hsv, thresholds_.color_tolerance);

    // Combine scores
    float final_score = shape_score * 0.6f + color_score * 0.4f;

    return final_score;
}

float SignClassifier::analyzeShape(const cv::Mat& roi_image, int expected_sides) {
    cv::Mat gray;
    cv::cvtColor(roi_image, gray, cv::COLOR_BGR2GRAY);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(gray, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    if (contours.empty()) return 0.0f;

    // Find the largest contour
    auto largest_contour = std::max_element(contours.begin(), contours.end(),
        [](const auto& a, const auto& b) { return cv::contourArea(a) < cv::contourArea(b); });

    if (largest_contour == contours.end()) return 0.0f;

    return geometry::isShapePolygon(*largest_contour, expected_sides, thresholds_.shape_tolerance) ? 1.0f : 0.0f;
}

float SignClassifier::analyzeColor(const cv::Mat& roi_image, const cv::Scalar& target_color, float tolerance) {
    cv::Mat hsv;
    cv::cvtColor(roi_image, hsv, cv::COLOR_BGR2HSV);

    cv::Scalar lower = cv::Scalar(
        std::max(0.0, target_color[0] - tolerance),
        std::max(0.0, target_color[1] - tolerance),
        std::max(0.0, target_color[2] - tolerance)
    );

    cv::Scalar upper = cv::Scalar(
        std::min(179.0, target_color[0] + tolerance),
        std::min(255.0, target_color[1] + tolerance),
        std::min(255.0, target_color[2] + tolerance)
    );

    cv::Mat mask;
    cv::inRange(hsv, lower, upper, mask);

    int total_pixels = roi_image.rows * roi_image.cols;
    int matching_pixels = cv::countNonZero(mask);

    return total_pixels > 0 ? static_cast<float>(matching_pixels) / total_pixels : 0.0f;
}

cv::Mat SignClassifier::preprocessForModel(const cv::Mat& image) {
    cv::Mat resized;
    cv::resize(image, resized, model_input_size_);

    // Convert to float and normalize [0, 1]
    resized.convertTo(resized, CV_32F, 1.0 / 255.0);

    // Create blob with NCHW format (batch_size=1, channels=3, height, width)
    cv::Mat blob = cv::dnn::blobFromImage(resized, 1.0, model_input_size_, cv::Scalar(), true, false, CV_32F);

    return blob;
}

std::pair<std::string, float> SignClassifier::postprocessModelOutput(const cv::Mat& output) {
    // Assume output is a 1D vector with class probabilities
    cv::Mat flat = output.reshape(1, 1);

    double min_val, max_val;
    cv::Point min_loc, max_loc;
    cv::minMaxLoc(flat, &min_val, &max_val, &min_loc, &max_loc);

    int class_id = max_loc.x;
    float confidence = static_cast<float>(max_val);

    std::string label = "Other";
    if (class_id >= 0 && class_id < static_cast<int>(class_labels_.size())) {
        label = class_labels_[class_id];
    }

    return {label, confidence};
}

float SignClassifier::analyzeShapeFromContour(const std::vector<cv::Point>& contour, int expected_sides) {
    if (contour.empty()) return 0.0f;

    return geometry::isShapePolygon(contour, expected_sides, thresholds_.shape_tolerance) ? 1.0f : 0.0f;
}

} // namespace traffic_sign_recognition