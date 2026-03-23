#include "Geometry.hpp"
#include <algorithm>
#include <cmath>

namespace traffic_sign_recognition {

// Geometry utility functions implementation

namespace geometry {

float calculateIoU(const cv::Rect& a, const cv::Rect& b) {
    // Calculate intersection area
    int x1 = std::max(a.x, b.x);
    int y1 = std::max(a.y, b.y);
    int x2 = std::min(a.x + a.width, b.x + b.width);
    int y2 = std::min(a.y + a.height, b.y + b.height);

    if (x2 <= x1 || y2 <= y1) {
        return 0.0f;
    }

    float intersection = static_cast<float>((x2 - x1) * (y2 - y1));
    float area_a = static_cast<float>(a.width * a.height);
    float area_b = static_cast<float>(b.width * b.height);
    float union_area = area_a + area_b - intersection;

    return union_area > 0.0f ? intersection / union_area : 0.0f;
}

cv::Point2f calculateCenter(const cv::Rect& rect) {
    return cv::Point2f(
        rect.x + rect.width * 0.5f,
        rect.y + rect.height * 0.5f
    );
}

float calculateDistance(const cv::Point2f& a, const cv::Point2f& b) {
    float dx = a.x - b.x;
    float dy = a.y - b.y;
    return std::sqrt(dx * dx + dy * dy);
}

float calculateAspectRatio(const cv::Rect& rect) {
    return rect.height > 0 ? static_cast<float>(rect.width) / rect.height : 0.0f;
}

bool isRectLargelyContained(const cv::Rect& inner, const cv::Rect& outer, float threshold) {
    float iou = calculateIoU(inner, outer);
    float inner_area = static_cast<float>(inner.width * inner.height);
    float outer_area = static_cast<float>(outer.width * outer.height);

    if (outer_area == 0.0f) return false;

    float containment_ratio = iou * (inner_area + outer_area) / inner_area;
    return containment_ratio >= threshold;
}

cv::Rect expandRect(const cv::Rect& rect, float factor, const cv::Size& image_size) {
    cv::Point2f center = calculateCenter(rect);
    float new_width = rect.width * factor;
    float new_height = rect.height * factor;

    cv::Rect expanded(
        static_cast<int>(center.x - new_width * 0.5f),
        static_cast<int>(center.y - new_height * 0.5f),
        static_cast<int>(new_width),
        static_cast<int>(new_height)
    );

    // Clamp to image boundaries
    expanded.x = std::max(0, expanded.x);
    expanded.y = std::max(0, expanded.y);
    expanded.width = std::min(expanded.width, image_size.width - expanded.x);
    expanded.height = std::min(expanded.height, image_size.height - expanded.y);

    return expanded;
}

std::vector<cv::Point> approximateContour(const std::vector<cv::Point>& contour, double epsilon_factor) {
    std::vector<cv::Point> approx;
    double epsilon = epsilon_factor * cv::arcLength(contour, true);
    cv::approxPolyDP(contour, approx, epsilon, true);
    return approx;
}

float calculateCircularity(const std::vector<cv::Point>& contour) {
    if (contour.empty()) return 0.0f;

    double area = cv::contourArea(contour);
    double perimeter = cv::arcLength(contour, true);

    if (perimeter <= 0.0) return 0.0f;

    // Circularity = 4π * area / perimeter²
    return static_cast<float>(4.0 * M_PI * area / (perimeter * perimeter));
}

float calculateConvexity(const std::vector<cv::Point>& contour) {
    if (contour.empty()) return 0.0f;

    double contour_area = cv::contourArea(contour);
    if (contour_area <= 0.0) return 0.0f;

    std::vector<cv::Point> hull;
    cv::convexHull(contour, hull);
    double hull_area = cv::contourArea(hull);

    return hull_area > 0.0 ? static_cast<float>(contour_area / hull_area) : 0.0f;
}

bool isShapePolygon(const std::vector<cv::Point>& contour, int expected_sides, float tolerance) {
    std::vector<cv::Point> approx = approximateContour(contour, 0.02);

    int actual_sides = static_cast<int>(approx.size());
    int diff = std::abs(actual_sides - expected_sides);
    int max_diff = static_cast<int>(expected_sides * tolerance);

    return diff <= max_diff;
}

float calculateShapeRegularity(const std::vector<cv::Point>& contour) {
    if (contour.size() < 3) return 0.0f;

    // Fit ellipse and compare areas
    cv::RotatedRect ellipse = cv::fitEllipse(contour);
    double contour_area = cv::contourArea(contour);
    double ellipse_area = M_PI * ellipse.size.width * ellipse.size.height / 4.0;

    if (ellipse_area <= 0.0) return 0.0f;

    return static_cast<float>(std::min(contour_area / ellipse_area, ellipse_area / contour_area));
}

} // namespace geometry

} // namespace traffic_sign_recognition