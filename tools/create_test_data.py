#!/usr/bin/env python3
"""
Create test images with simulated traffic signs for demonstration.
This script generates synthetic traffic sign-like shapes for testing the pipeline.
"""

import cv2
import numpy as np
import os
from pathlib import Path

def create_test_images():
    """Create test images with different colored shapes simulating traffic signs."""

    # Create output directory
    output_dir = Path("data/images")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Image dimensions
    width, height = 640, 480

    # Test image 1: Red octagon (Stop sign)
    img1 = np.zeros((height, width, 3), dtype=np.uint8)
    img1.fill(50)  # Dark background

    # Draw red octagon
    center = (320, 240)
    radius = 60
    # Create octagon points
    points = []
    for i in range(8):
        angle = i * np.pi / 4
        x = int(center[0] + radius * np.cos(angle))
        y = int(center[1] + radius * np.sin(angle))
        points.append([x, y])

    cv2.fillPoly(img1, [np.array(points)], (0, 0, 255))  # Red fill
    cv2.putText(img1, "STOP", (290, 250), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.imwrite(str(output_dir / "test_stop_sign.jpg"), img1)
    print(f"Created: {output_dir}/test_stop_sign.jpg")

    # Test image 2: Red triangle (Yield sign)
    img2 = np.zeros((height, width, 3), dtype=np.uint8)
    img2.fill(60)  # Slightly different background

    # Draw red triangle
    triangle_pts = np.array([[320, 180], [270, 280], [370, 280]], np.int32)
    cv2.fillPoly(img2, [triangle_pts], (0, 0, 200))  # Red fill
    cv2.putText(img2, "YIELD", (280, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.imwrite(str(output_dir / "test_yield_sign.jpg"), img2)
    print(f"Created: {output_dir}/test_yield_sign.jpg")

    # Test image 3: White circle with red border (Speed limit sign)
    img3 = np.zeros((height, width, 3), dtype=np.uint8)
    img3.fill(70)  # Background

    # Draw white circle with red border
    cv2.circle(img3, center, 70, (0, 0, 255), 8)  # Red border
    cv2.circle(img3, center, 62, (255, 255, 255), -1)  # White fill
    cv2.putText(img3, "50", (300, 255), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 3)
    cv2.imwrite(str(output_dir / "test_speed_limit.jpg"), img3)
    print(f"Created: {output_dir}/test_speed_limit.jpg")

    # Test image 4: Blue rectangle (Information sign)
    img4 = np.zeros((height, width, 3), dtype=np.uint8)
    img4.fill(40)  # Background

    # Draw blue rectangle
    cv2.rectangle(img4, (270, 190), (370, 290), (200, 100, 0), -1)  # Blue fill
    cv2.putText(img4, "INFO", (285, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.imwrite(str(output_dir / "test_info_sign.jpg"), img4)
    print(f"Created: {output_dir}/test_info_sign.jpg")

    # Test image 5: Multiple signs in one image
    img5 = np.zeros((height, width, 3), dtype=np.uint8)
    img5.fill(30)  # Dark background

    # Small red circle (stop-like)
    cv2.circle(img5, (150, 150), 30, (0, 0, 255), -1)

    # Small blue rectangle
    cv2.rectangle(img5, (400, 120), (480, 180), (200, 100, 0), -1)

    # Small red triangle
    tri_pts = np.array([[320, 300], [290, 350], [350, 350]], np.int32)
    cv2.fillPoly(img5, [tri_pts], (0, 0, 200))

    cv2.imwrite(str(output_dir / "test_multiple_signs.jpg"), img5)
    print(f"Created: {output_dir}/test_multiple_signs.jpg")

    print("\nTest images created successfully!")
    print("You can now run:")
    print("  ./build/traffic-sign-recognition data/images/ output_images/")

if __name__ == "__main__":
    create_test_images()