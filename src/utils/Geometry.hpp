#pragma once

#include <opencv2/opencv.hpp>
#include <string>
#include <memory>

namespace traffic_sign_recognition {

/**
 * @brief Structure representing a detected traffic sign
 */
struct SignDetection {
    cv::Rect bbox;           ///< Bounding box of the detection
    std::string label;       ///< Sign class label (Stop, Yield, SpeedLimit, Other)
    float confidence;        ///< Detection confidence [0.0, 1.0]
    int track_id;           ///< Unique tracking ID (-1 if not tracked)
    int64_t timestamp_ms;   ///< Timestamp in milliseconds

    SignDetection()
        : bbox(0, 0, 0, 0)
        , label("Unknown")
        , confidence(0.0f)
        , track_id(-1)
        , timestamp_ms(0) {}

    SignDetection(const cv::Rect& bbox, const std::string& label,
                 float confidence, int track_id = -1, int64_t timestamp_ms = 0)
        : bbox(bbox)
        , label(label)
        , confidence(confidence)
        , track_id(track_id)
        , timestamp_ms(timestamp_ms) {}
};

/**
 * @brief Configuration parameters for the traffic sign recognition pipeline
 */
struct PipelineConfig {
    // Detection parameters - tuned for real-world conditions
    bool use_color_detection = true;
    bool use_shape_detection = true;
    float min_detection_area = 200.0f;      ///< Minimum area in pixels (reduced for distant signs)
    float max_detection_area = 80000.0f;    ///< Maximum area in pixels (increased for close signs)

    // Classification parameters - more lenient for real images
    float classification_threshold = 0.3f;   ///< Minimum confidence for classification (reduced)
    std::string model_path = "";            ///< Path to ONNX model (if using neural network)

    // Tracking parameters
    float iou_threshold = 0.3f;             ///< IoU threshold for track association
    int max_frames_to_track = 5;            ///< Maximum frames to track without detection

    // Temporal filtering parameters - more tolerant for real images
    int temporal_window_size = 7;           ///< Number of frames for temporal smoothing
    float temporal_confidence_threshold = 0.4f;  ///< Minimum confidence for temporal vote (reduced)

    // Output parameters
    bool enable_json_logging = true;
    bool enable_video_overlay = true;
    std::string output_json_path = "detections.json";
    std::string output_video_path = "output.mp4";

    // Debug parameters
    bool debug_mode = false;
    bool save_debug_images = false;
    std::string debug_output_dir = "debug/";
};

/**
 * @brief Geometry utility functions for traffic sign detection and tracking
 */
namespace geometry {

/**
 * @brief Calculate Intersection over Union (IoU) of two rectangles
 * @param a First rectangle
 * @param b Second rectangle
 * @return IoU value [0.0, 1.0]
 */
float calculateIoU(const cv::Rect& a, const cv::Rect& b);

/**
 * @brief Calculate center point of a rectangle
 * @param rect Input rectangle
 * @return Center point
 */
cv::Point2f calculateCenter(const cv::Rect& rect);

/**
 * @brief Calculate Euclidean distance between two points
 * @param a First point
 * @param b Second point
 * @return Distance value
 */
float calculateDistance(const cv::Point2f& a, const cv::Point2f& b);

/**
 * @brief Calculate aspect ratio (width/height) of a rectangle
 * @param rect Input rectangle
 * @return Aspect ratio
 */
float calculateAspectRatio(const cv::Rect& rect);

/**
 * @brief Check if inner rectangle is largely contained within outer rectangle
 * @param inner Inner rectangle
 * @param outer Outer rectangle
 * @param threshold Containment threshold [0.0, 1.0]
 * @return true if inner is contained within threshold
 */
bool isRectLargelyContained(const cv::Rect& inner, const cv::Rect& outer, float threshold = 0.7f);

/**
 * @brief Expand rectangle by a factor, clamped to image boundaries
 * @param rect Original rectangle
 * @param factor Expansion factor (1.0 = no change, 1.5 = 50% larger)
 * @param image_size Image size for boundary clamping
 * @return Expanded rectangle
 */
cv::Rect expandRect(const cv::Rect& rect, float factor = 1.1f, const cv::Size& image_size = cv::Size(0, 0));

/**
 * @brief Approximate contour as polygon
 * @param contour Input contour
 * @param epsilon_factor Factor for epsilon calculation (typical: 0.01-0.05)
 * @return Approximated polygon points
 */
std::vector<cv::Point> approximateContour(const std::vector<cv::Point>& contour, double epsilon_factor = 0.02);

/**
 * @brief Calculate circularity measure (4π*area/perimeter²)
 * @param contour Input contour
 * @return Circularity [0.0, 1.0] where 1.0 is perfect circle
 */
float calculateCircularity(const std::vector<cv::Point>& contour);

/**
 * @brief Calculate convexity ratio (area/convex_hull_area)
 * @param contour Input contour
 * @return Convexity [0.0, 1.0] where 1.0 is perfectly convex
 */
float calculateConvexity(const std::vector<cv::Point>& contour);

/**
 * @brief Check if contour approximates a polygon with expected number of sides
 * @param contour Input contour
 * @param expected_sides Expected number of sides (e.g., 3=triangle, 4=rectangle, 8=octagon)
 * @param tolerance Tolerance factor [0.0, 1.0] for side count variation
 * @return true if contour matches expected polygon shape
 */
bool isShapePolygon(const std::vector<cv::Point>& contour, int expected_sides, float tolerance = 0.15f);

/**
 * @brief Calculate shape regularity using ellipse fitting
 * @param contour Input contour
 * @return Regularity [0.0, 1.0] where 1.0 is perfectly regular
 */
float calculateShapeRegularity(const std::vector<cv::Point>& contour);

} // namespace geometry

} // namespace traffic_sign_recognition