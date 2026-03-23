#!/usr/bin/env python3
"""
Extract frames from video files for testing and analysis.
"""

import cv2
import os
import argparse
from pathlib import Path

def extract_frames(video_path, output_dir, frame_interval=30, max_frames=100):
    """Extract frames from video at specified intervals."""

    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Open video
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Error: Cannot open video {video_path}")
        return False

    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0

    print(f"Video info: {total_frames} frames, {fps:.1f} FPS, {duration:.1f}s")

    frame_count = 0
    extracted_count = 0

    while cap.isOpened() and extracted_count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        # Extract frame at intervals
        if frame_count % frame_interval == 0:
            timestamp = frame_count / fps if fps > 0 else frame_count
            filename = f"frame_{extracted_count:05d}_t{timestamp:.2f}s.jpg"
            output_path = output_dir / filename

            cv2.imwrite(str(output_path), frame)
            print(f"Extracted frame {extracted_count + 1}/{max_frames}: {filename}")
            extracted_count += 1

        frame_count += 1

    cap.release()
    print(f"Extraction complete: {extracted_count} frames saved to {output_dir}")
    return True

def main():
    parser = argparse.ArgumentParser(description="Extract frames from video files")
    parser.add_argument("video", help="Input video file")
    parser.add_argument("output", help="Output directory for frames")
    parser.add_argument("--interval", type=int, default=30,
                       help="Frame extraction interval (default: 30)")
    parser.add_argument("--max-frames", type=int, default=100,
                       help="Maximum number of frames to extract (default: 100)")

    args = parser.parse_args()

    if not os.path.exists(args.video):
        print(f"Error: Video file '{args.video}' not found")
        return 1

    success = extract_frames(args.video, args.output, args.interval, args.max_frames)
    return 0 if success else 1

if __name__ == "__main__":
    exit(main())