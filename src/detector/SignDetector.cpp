#include "SignDetector.hpp"
#include "../utils/Logger.hpp"
#include "../utils/Geometry.hpp"
#include <algorithm>
#include <numeric>

namespace traffic_sign_recognition {

SignDetector::SignDetector(const PipelineConfig& config) : config_(config) {
    LOG_INFO("Initializing SignDetector with color and shape-based detection");
}

std::vector<cv::Rect> SignDetector::detectCandidates(const cv::Mat& frame) {
    if (frame.empty()) {
        LOG_WARNING("Empty frame provided to detector");
        return {};
    }

    std::vector<cv::Rect> all_candidates;

    if (config_.use_color_detection) {
        // Detect red objects (stop signs, warning signs)
        auto red_contours = detectRedObjects(frame);
        auto red_rects = contoursToRects(red_contours);
        all_candidates.insert(all_candidates.end(), red_rects.begin(), red_rects.end());

        // Detect blue objects (information signs)
        auto blue_contours = detectBlueObjects(frame);
        auto blue_rects = contoursToRects(blue_contours);
        all_candidates.insert(all_candidates.end(), blue_rects.begin(), blue_rects.end());

        // Detect white objects (speed limit signs)
        auto white_contours = detectWhiteObjects(frame);
        auto white_rects = contoursToRects(white_contours);
        all_candidates.insert(all_candidates.end(), white_rects.begin(), white_rects.end());
    }

    if (config_.use_shape_detection) {
        // Additional shape-based detection can be added here
        // For now, we rely primarily on color detection
    }

    // Apply non-maximum suppression to remove overlapping detections
    auto nms_candidates = nonMaximumSuppression(all_candidates, 0.3f);

    LOG_DEBUG_F("Detected %zu candidates before NMS, %zu after NMS",
                all_candidates.size(), nms_candidates.size());

    return nms_candidates;
}

void SignDetector::updateConfig(const PipelineConfig& config) {
    config_ = config;
    LOG_DEBUG("Updated SignDetector configuration");
}

std::vector<std::vector<cv::Point>> SignDetector::detectRedObjects(const cv::Mat& frame) {
    cv::Mat hsv;
    cv::cvtColor(frame, hsv, cv::COLOR_BGR2HSV);

    // Create mask for red color (two ranges due to hue wrap-around)
    cv::Mat mask1, mask2, red_mask;
    cv::inRange(hsv, color_ranges_.red_lower1, color_ranges_.red_upper1, mask1);
    cv::inRange(hsv, color_ranges_.red_lower2, color_ranges_.red_upper2, mask2);
    cv::bitwise_or(mask1, mask2, red_mask);

    // Morphological operations to clean up the mask
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5));
    cv::morphologyEx(red_mask, red_mask, cv::MORPH_OPEN, kernel);
    cv::morphologyEx(red_mask, red_mask, cv::MORPH_CLOSE, kernel);

    // Find contours
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(red_mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    // Filter contours by area and shape
    return filterContoursByShape(contours, config_.min_detection_area, config_.max_detection_area);
}

std::vector<std::vector<cv::Point>> SignDetector::detectBlueObjects(const cv::Mat& frame) {
    cv::Mat hsv;
    cv::cvtColor(frame, hsv, cv::COLOR_BGR2HSV);

    // Create mask for blue color
    cv::Mat blue_mask;
    cv::inRange(hsv, color_ranges_.blue_lower, color_ranges_.blue_upper, blue_mask);

    // Morphological operations
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5));
    cv::morphologyEx(blue_mask, blue_mask, cv::MORPH_OPEN, kernel);
    cv::morphologyEx(blue_mask, blue_mask, cv::MORPH_CLOSE, kernel);

    // Find contours
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(blue_mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    return filterContoursByShape(contours, config_.min_detection_area, config_.max_detection_area);
}

std::vector<std::vector<cv::Point>> SignDetector::detectWhiteObjects(const cv::Mat& frame) {
    cv::Mat hsv;
    cv::cvtColor(frame, hsv, cv::COLOR_BGR2HSV);

    // Create mask for white/light colored objects
    cv::Mat white_mask;
    cv::inRange(hsv, color_ranges_.white_lower, color_ranges_.white_upper, white_mask);

    // Find edges to help with white objects that might blend with background
    cv::Mat gray, edges;
    cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    cv::Canny(gray, edges, 50, 150);

    // Combine white mask with edge information
    cv::bitwise_and(white_mask, edges, white_mask);

    // Morphological operations
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3));
    cv::morphologyEx(white_mask, white_mask, cv::MORPH_CLOSE, kernel);

    // Find contours
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(white_mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    return filterContoursByShape(contours, config_.min_detection_area, config_.max_detection_area);
}

std::vector<std::vector<cv::Point>> SignDetector::filterContoursByShape(
    const std::vector<std::vector<cv::Point>>& contours,
    float min_area, float max_area) {

    std::vector<std::vector<cv::Point>> filtered;

    for (const auto& contour : contours) {
        if (contour.size() < 5) continue; // Need at least 5 points for meaningful shape analysis

        // Check area
        double area = cv::contourArea(contour);
        if (area < min_area || area > max_area) continue;

        // Check aspect ratio (traffic signs are typically not extremely elongated)
        cv::Rect bounding_rect = cv::boundingRect(contour);
        float aspect_ratio = geometry::calculateAspectRatio(bounding_rect);
        if (aspect_ratio < 0.2f || aspect_ratio > 5.0f) continue; // More tolerant for perspective

        // Check contour solidity (ratio of contour area to convex hull area)
        float convexity = geometry::calculateConvexity(contour);
        if (convexity < 0.4f) continue; // More tolerant for real-world shapes

        // Check if contour is reasonably circular or polygonal
        float circularity = geometry::calculateCircularity(contour);
        if (circularity > 0.15f) { // More tolerant threshold for real images
            filtered.push_back(contour);
            continue;
        }

        // Check for polygon shapes (triangle, rectangle, octagon)
        bool is_polygon = false;
        for (int sides = 3; sides <= 8; ++sides) {
            if (geometry::isShapePolygon(contour, sides, 0.35f)) { // More tolerant for real perspective
                is_polygon = true;
                break;
            }
        }

        if (is_polygon) {
            filtered.push_back(contour);
        }
    }

    return filtered;
}

std::vector<cv::Rect> SignDetector::contoursToRects(const std::vector<std::vector<cv::Point>>& contours) {
    std::vector<cv::Rect> rects;
    rects.reserve(contours.size());

    for (const auto& contour : contours) {
        cv::Rect bounding_rect = cv::boundingRect(contour);
        rects.push_back(bounding_rect);
    }

    return rects;
}

std::vector<cv::Rect> SignDetector::nonMaximumSuppression(const std::vector<cv::Rect>& rects,
                                                         float overlap_threshold) {
    if (rects.empty()) return {};

    // Create vector of indices sorted by rectangle area (largest first)
    std::vector<size_t> indices(rects.size());
    std::iota(indices.begin(), indices.end(), 0);
    std::sort(indices.begin(), indices.end(), [&rects](size_t a, size_t b) {
        int area_a = rects[a].width * rects[a].height;
        int area_b = rects[b].width * rects[b].height;
        return area_a > area_b;
    });

    std::vector<bool> suppressed(rects.size(), false);
    std::vector<cv::Rect> result;

    for (size_t i : indices) {
        if (suppressed[i]) continue;

        result.push_back(rects[i]);

        // Suppress overlapping rectangles
        for (size_t j = 0; j < rects.size(); ++j) {
            if (i == j || suppressed[j]) continue;

            float iou = calculateIoU(rects[i], rects[j]);
            if (iou > overlap_threshold) {
                suppressed[j] = true;
            }
        }
    }

    return result;
}

float SignDetector::calculateIoU(const cv::Rect& a, const cv::Rect& b) {
    return geometry::calculateIoU(a, b);
}

} // namespace traffic_sign_recognition