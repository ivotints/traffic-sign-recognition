#include <opencv2/opencv.hpp>
#include <iostream>
#include <filesystem>

using namespace cv;

void createTestImages() {
    // Create output directory
    std::filesystem::create_directories("data/images");

    // Image dimensions
    int width = 640, height = 480;

    // Test image 1: Red octagon (Stop sign)
    Mat img1(height, width, CV_8UC3, Scalar(50, 50, 50));

    // Draw red octagon
    Point center(320, 240);
    int radius = 60;
    std::vector<Point> octagon_pts;
    for (int i = 0; i < 8; ++i) {
        double angle = i * CV_PI / 4;
        int x = center.x + radius * cos(angle);
        int y = center.y + radius * sin(angle);
        octagon_pts.push_back(Point(x, y));
    }

    fillPoly(img1, octagon_pts, Scalar(0, 0, 255));  // Red fill
    putText(img1, "STOP", Point(280, 250), FONT_HERSHEY_SIMPLEX, 1, Scalar(255, 255, 255), 2);
    imwrite("data/images/test_stop_sign.jpg", img1);
    std::cout << "Created: data/images/test_stop_sign.jpg" << std::endl;

    // Test image 2: Red triangle (Yield sign)
    Mat img2(height, width, CV_8UC3, Scalar(60, 60, 60));

    std::vector<Point> triangle_pts = {Point(320, 180), Point(270, 280), Point(370, 280)};
    fillPoly(img2, triangle_pts, Scalar(0, 0, 200));  // Red fill
    putText(img2, "YIELD", Point(270, 260), FONT_HERSHEY_SIMPLEX, 0.8, Scalar(255, 255, 255), 2);
    imwrite("data/images/test_yield_sign.jpg", img2);
    std::cout << "Created: data/images/test_yield_sign.jpg" << std::endl;

    // Test image 3: White circle with red border (Speed limit sign)
    Mat img3(height, width, CV_8UC3, Scalar(70, 70, 70));

    circle(img3, center, 70, Scalar(0, 0, 255), 8);  // Red border
    circle(img3, center, 62, Scalar(255, 255, 255), -1);  // White fill
    putText(img3, "50", Point(300, 255), FONT_HERSHEY_SIMPLEX, 2, Scalar(0, 0, 0), 3);
    imwrite("data/images/test_speed_limit.jpg", img3);
    std::cout << "Created: data/images/test_speed_limit.jpg" << std::endl;

    // Test image 4: Blue rectangle (Information sign)
    Mat img4(height, width, CV_8UC3, Scalar(40, 40, 40));

    rectangle(img4, Point(270, 190), Point(370, 290), Scalar(200, 100, 0), -1);  // Blue fill
    putText(img4, "INFO", Point(285, 250), FONT_HERSHEY_SIMPLEX, 0.8, Scalar(255, 255, 255), 2);
    imwrite("data/images/test_info_sign.jpg", img4);
    std::cout << "Created: data/images/test_info_sign.jpg" << std::endl;

    // Test image 5: Multiple signs in one image
    Mat img5(height, width, CV_8UC3, Scalar(30, 30, 30));

    // Small red circle (stop-like)
    circle(img5, Point(150, 150), 30, Scalar(0, 0, 255), -1);

    // Small blue rectangle
    rectangle(img5, Point(400, 120), Point(480, 180), Scalar(200, 100, 0), -1);

    // Small red triangle
    std::vector<Point> tri_pts = {Point(320, 300), Point(290, 350), Point(350, 350)};
    fillPoly(img5, tri_pts, Scalar(0, 0, 200));

    imwrite("data/images/test_multiple_signs.jpg", img5);
    std::cout << "Created: data/images/test_multiple_signs.jpg" << std::endl;

    std::cout << "\nTest images created successfully!" << std::endl;
    std::cout << "You can now run:" << std::endl;
    std::cout << "  ./build/traffic-sign-recognition data/images/ output_images/" << std::endl;
}

int main() {
    try {
        createTestImages();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
}