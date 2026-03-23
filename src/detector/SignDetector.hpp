#pragma once

#include "../utils/Geometry.hpp"
#include <opencv2/opencv.hpp>
#include <vector>

namespace traffic_sign_recognition {

/**
 * @brief Traffic sign detector using color and shape-based methods
 */
class SignDetector {
public:
    explicit SignDetector(const PipelineConfig& config);
    ~SignDetector() = default;

    /**
     * @brief Detect traffic sign candidates in a frame
     * @param frame Input image frame
     * @return Vector of bounding boxes for detected candidates
     */
    std::vector<cv::Rect> detectCandidates(const cv::Mat& frame);

    /**
     * @brief Update detector configuration
     * @param config New configuration parameters
     */
    void updateConfig(const PipelineConfig& config);

private:
    /**
     * @brief Detect red objects (Stop signs, some warning signs)
     * @param frame Input frame
     * @return Vector of red object contours
     */
    std::vector<std::vector<cv::Point>> detectRedObjects(const cv::Mat& frame);

    /**
     * @brief Detect blue objects (Information signs)
     * @param frame Input frame
     * @return Vector of blue object contours
     */
    std::vector<std::vector<cv::Point>> detectBlueObjects(const cv::Mat& frame);

    /**
     * @brief Detect white objects with colored borders (Speed limit signs)
     * @param frame Input frame
     * @return Vector of white object contours
     */
    std::vector<std::vector<cv::Point>> detectWhiteObjects(const cv::Mat& frame);

    /**
     * @brief Filter contours by shape characteristics
     * @param contours Input contours
     * @param min_area Minimum area threshold
     * @param max_area Maximum area threshold
     * @return Filtered contours
     */
    std::vector<std::vector<cv::Point>> filterContoursByShape(
        const std::vector<std::vector<cv::Point>>& contours,
        float min_area, float max_area);

    /**
     * @brief Convert contours to bounding rectangles
     * @param contours Input contours
     * @return Vector of bounding rectangles
     */
    std::vector<cv::Rect> contoursToRects(const std::vector<std::vector<cv::Point>>& contours);

    /**
     * @brief Remove overlapping detections
     * @param rects Input rectangles
     * @param overlap_threshold IoU threshold for considering rectangles as overlapping
     * @return Non-overlapping rectangles
     */
    std::vector<cv::Rect> nonMaximumSuppression(const std::vector<cv::Rect>& rects,
                                               float overlap_threshold = 0.3f);

    /**
     * @brief Calculate Intersection over Union (IoU) of two rectangles
     * @param a First rectangle
     * @param b Second rectangle
     * @return IoU value [0.0, 1.0]
     */
    float calculateIoU(const cv::Rect& a, const cv::Rect& b);

    PipelineConfig config_;

    // HSV color ranges for different sign types
    struct ColorRanges {
        // Red color range (stop signs, warning signs) - more tolerant for real conditions
        cv::Scalar red_lower1 = cv::Scalar(0, 50, 50);      // Lower saturation and value thresholds
        cv::Scalar red_upper1 = cv::Scalar(15, 255, 255);   // Wider hue range
        cv::Scalar red_lower2 = cv::Scalar(165, 50, 50);    // Lower saturation threshold
        cv::Scalar red_upper2 = cv::Scalar(179, 255, 255);

        // Blue color range (information signs) - more tolerant
        cv::Scalar blue_lower = cv::Scalar(90, 50, 50);     // Wider hue range, lower sat/val
        cv::Scalar blue_upper = cv::Scalar(140, 255, 255);

        // White color range (speed limit signs background) - more tolerant
        cv::Scalar white_lower = cv::Scalar(0, 0, 150);     // Lower brightness threshold
        cv::Scalar white_upper = cv::Scalar(179, 50, 255);  // Higher saturation tolerance
    } color_ranges_;
};

} // namespace traffic_sign_recognition