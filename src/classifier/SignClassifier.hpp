#pragma once

#include "../utils/Geometry.hpp"
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <string>
#include <memory>

namespace traffic_sign_recognition {

/**
 * @brief Traffic sign classifier for determining sign types
 */
class SignClassifier {
public:
    explicit SignClassifier(const PipelineConfig& config);
    ~SignClassifier() = default;

    /**
     * @brief Initialize the classifier (load model if specified)
     * @return true if initialization successful, false otherwise
     */
    bool initialize();

    /**
     * @brief Classify a detected region of interest
     * @param frame Input image frame
     * @param roi Region of interest bounding box
     * @return SignDetection with classification result
     */
    SignDetection classify(const cv::Mat& frame, const cv::Rect& roi);

    /**
     * @brief Update classifier configuration
     * @param config New configuration parameters
     */
    void updateConfig(const PipelineConfig& config);

    /**
     * @brief Check if neural network model is available
     * @return true if model is loaded and available
     */
    bool isModelLoaded() const { return model_loaded_; }

private:
    /**
     * @brief Classify using traditional computer vision methods
     * @param roi_image Region of interest image
     * @return Classification result
     */
    SignDetection classifyTraditional(const cv::Mat& roi_image);

    /**
     * @brief Classify using neural network model
     * @param roi_image Region of interest image
     * @return Classification result
     */
    SignDetection classifyWithModel(const cv::Mat& roi_image);

    /**
     * @brief Detect stop sign characteristics
     * @param roi_image ROI image
     * @return confidence score [0.0, 1.0]
     */
    float detectStopSign(const cv::Mat& roi_image);

    /**
     * @brief Detect yield sign characteristics
     * @param roi_image ROI image
     * @return confidence score [0.0, 1.0]
     */
    float detectYieldSign(const cv::Mat& roi_image);

    /**
     * @brief Detect speed limit sign characteristics
     * @param roi_image ROI image
     * @return confidence score [0.0, 1.0]
     */
    float detectSpeedLimitSign(const cv::Mat& roi_image);

    /**
     * @brief Analyze shape characteristics
     * @param roi_image ROI image
     * @param expected_sides Expected number of polygon sides
     * @return confidence score [0.0, 1.0]
     */
    float analyzeShape(const cv::Mat& roi_image, int expected_sides);

    /**
     * @brief Analyze shape characteristics from contour
     * @param contour Input contour
     * @param expected_sides Expected number of polygon sides
     * @return confidence score [0.0, 1.0]
     */
    float analyzeShapeFromContour(const std::vector<cv::Point>& contour, int expected_sides);

    /**
     * @brief Analyze color distribution
     * @param roi_image ROI image
     * @param target_color Target color in HSV
     * @param tolerance Color tolerance
     * @return confidence score [0.0, 1.0]
     */
    float analyzeColor(const cv::Mat& roi_image, const cv::Scalar& target_color,
                      float tolerance = 30.0f);

    /**
     * @brief Preprocess image for neural network
     * @param image Input image
     * @return Preprocessed blob
     */
    cv::Mat preprocessForModel(const cv::Mat& image);

    /**
     * @brief Post-process model output
     * @param output Model output
     * @return Classification result with confidence
     */
    std::pair<std::string, float> postprocessModelOutput(const cv::Mat& output);

    PipelineConfig config_;
    cv::dnn::Net net_;
    bool model_loaded_ = false;

    // Standard input size for neural network
    cv::Size model_input_size_ = cv::Size(224, 224);

    // Class labels
    std::vector<std::string> class_labels_ = {
        "Stop", "Yield", "SpeedLimit", "Other"
    };

    // Color thresholds for traditional detection - tuned for real images
    struct TraditionalThresholds {
        cv::Scalar stop_red_hsv = cv::Scalar(0, 120, 80);      // More tolerant red for stop signs
        cv::Scalar yield_red_hsv = cv::Scalar(0, 120, 80);     // More tolerant red for yield signs
        cv::Scalar speed_white_hsv = cv::Scalar(0, 0, 150);    // Lower brightness threshold
        float color_tolerance = 50.0f;                         // Increased tolerance for real lighting
        float shape_tolerance = 0.25f;                         // More tolerance for perspective distortion
    } thresholds_;
};

} // namespace traffic_sign_recognition