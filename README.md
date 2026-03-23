# Traffic Sign Recognition - ADAS Pipeline

A professional-grade traffic sign recognition system designed for Advanced Driver Assistance Systems (ADAS). This C++ implementation provides real-time detection, classification, tracking, and temporal stabilization of traffic signs in video streams.

## Purpose

This project demonstrates a production-ready computer vision pipeline for automotive applications, featuring:

- **Real-time performance** optimized for embedded systems
- **Robust temporal filtering** to prevent classification flickering
- **Multi-object tracking** across video frames
- **Comprehensive logging** with JSON output for analysis
- **Modular architecture** supporting both traditional CV and neural network approaches

## Demonstration

The system successfully processes real-world traffic signs with optimized detection and classification:

### Speed Limit Sign Recognition

<p align="center">
  <img src="assets/speed.jpeg" alt="Speed Limit Sign Detection" width="45%">
  <img src="assets/speed2.jpeg" alt="Speed Limit Sign Detection 2" width="45%">
</p>

*Real-world speed limit signs detected and classified by the system with bounding boxes and confidence scores*

## Pipeline Architecture

The system implements a 4-stage processing pipeline:

1. **Detection**: Color and shape-based candidate detection
2. **Classification**: Sign type identification (Stop, Yield, Speed Limit, Other)
3. **Tracking**: IoU-based object association across frames
4. **Temporal Filtering**: Majority voting and confidence smoothing for stable results

```
Input Video → Detection → Classification → Tracking → Temporal Filter → Output
```

## Supported Sign Classes

- **Stop Signs**: Red octagonal signs
- **Yield Signs**: Red triangular signs
- **Speed Limit Signs**: Circular or rectangular signs with white background
- **Other**: General traffic signs not fitting specific categories

## System Requirements

### Dependencies

- **C++17** or later
- **OpenCV 4.x** (with DNN module for neural network support)
- **CMake 3.16+**
- **nlohmann/json** library
- **GoogleTest** (for unit tests, optional)
- **Eigen3** (optional, for advanced geometry operations)

### Platform Support

- Linux (Ubuntu 20.04+ recommended)
- Windows 10/11 (with Visual Studio 2019+)
- macOS (Xcode 12+)

## Quick Start

### Building the Project

```bash
# Clone the repository
git clone <repository-url>
cd traffic-sign-recognition

# Create build directory
mkdir build && cd build

# Configure with CMake
cmake .. -DCMAKE_BUILD_TYPE=Release

# Build the project
make -j$(nproc)

# Run tests (if GTest is available)
make test
```

### Basic Usage

```bash
# Process a video file
./traffic-sign-recognition input.mp4 output.mp4

# Process with debug output
./traffic-sign-recognition --debug input.mp4 output.mp4

# Process image directory
./traffic-sign-recognition images/ output_images/

# Use neural network model
./traffic-sign-recognition --model model.onnx input.mp4

# Adjust detection sensitivity
./traffic-sign-recognition --threshold 0.7 input.mp4
```

## Configuration Options

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--threshold` | 0.5 | Classification confidence threshold |
| `--window` | 7 | Temporal filtering window size |
| `--model` | - | Path to ONNX model file |
| `--debug` | false | Enable debug mode with verbose logging |
| `--no-video` | false | Disable video output (JSON only) |
| `--no-json` | false | Disable JSON logging |

## Performance Characteristics

### Typical Performance Metrics

- **Processing Speed**: 15-30 FPS on modern CPUs
- **Detection Accuracy**: 85-95% (depends on lighting and sign condition)
- **Memory Usage**: ~100-200 MB during processing
- **Temporal Stability**: 95%+ stable classification after 3-5 frames

### Optimization Features

- **Multi-threading**: Parallel processing where applicable
- **Memory Efficient**: Minimal memory allocation during runtime
- **CUDA Support**: GPU acceleration when NVIDIA GPU is available
- **ARM Optimized**: Compatible with embedded ARM processors

## Output Formats

### JSON Output Structure

```json
{
  "metadata": {
    "input_filename": "input.mp4",
    "video_width": 1920,
    "video_height": 1080,
    "fps": 30.0,
    "total_frames": 1800
  },
  "detections": [
    {
      "frame_number": 42,
      "timestamp_ms": 1400,
      "track_id": 1,
      "label": "Stop",
      "confidence": 0.92,
      "bbox": {"x": 450, "y": 200, "width": 120, "height": 120},
      "center": {"x": 510, "y": 260},
      "area": 14400
    }
  ],
  "summary": {
    "total_detections": 156,
    "detection_rate": 0.087,
    "label_counts": {
      "Stop": 45,
      "Yield": 23,
      "SpeedLimit": 67,
      "Other": 21
    }
  }
}
```

## Testing

The project includes comprehensive unit tests covering all major components:

```bash
# Run all tests
./build/traffic-sign-recognition_tests

# Run specific test suite
./build/traffic-sign-recognition_tests --gtest_filter="SignDetectorTest.*"

# Generate test coverage report
gcov -r src/*.cpp
```

## Development

### Project Structure

```
traffic-sign-recognition/
├── CMakeLists.txt              # Build configuration
├── README.md                   # This file
├── src/                        # Source code
│   ├── main.cpp               # Application entry point
│   ├── detector/              # Detection algorithms
│   ├── classifier/            # Classification methods
│   ├── tracking/              # Object tracking
│   ├── postprocess/           # Temporal filtering
│   ├── utils/                 # Utilities (logging, geometry, JSON)
│   └── pipeline/              # Main pipeline orchestration
├── tests/                     # Unit tests
├── data/                      # Sample data and test assets
│   ├── images/                # Test images
│   ├── labels/                # Ground truth annotations
│   └── videos/                # Test videos
├── models/                    # Pre-trained models (ONNX format)
└── tools/                     # Utility scripts
```

### Adding New Sign Classes

1. Update `class_labels_` in `SignClassifier.hpp`
2. Add detection logic in `SignClassifier.cpp`
3. Update color/shape thresholds as needed
4. Add corresponding test cases

### Integration with Neural Networks

The system supports ONNX models for classification:

```cpp
// Load custom model
config.model_path = "path/to/your/model.onnx";
SignClassifier classifier(config);
classifier.initialize();
```

## 🔧 Troubleshooting

### Common Issues

**Build Errors:**
- Ensure OpenCV is properly installed with development headers
- Check nlohmann/json is available (`sudo apt install nlohmann-json3-dev`)
- Verify C++17 compiler support

**Runtime Issues:**
- Low detection rate: Adjust `--threshold` parameter
- Flickering results: Increase `--window` size for temporal filtering
- Performance issues: Try `Release` build and check CPU/memory usage

### Debug Mode

Enable debug mode to diagnose issues:

```bash
./traffic-sign-recognition --debug input.mp4
```

This creates detailed debug images showing:
- Original frames
- Detection candidates
- Classification results
- Final filtered output

## Limitations

### Current Limitations

- **Lighting Conditions**: Performance degrades in very low light or high glare
- **Occlusion Handling**: Difficulties with partially occluded signs
- **Scale Sensitivity**: Optimized for signs at typical driving distances
- **Sign Variants**: Limited to common sign designs in training data

### Planned Improvements

- [ ] Neural network training for custom sign types
- [ ] Improved occlusion handling
- [ ] Support for night-time/IR imagery
- [ ] Integration with HD map data
- [ ] Real-time streaming interface

## Contributing

### Development Guidelines

1. Follow C++ Core Guidelines
2. Maintain test coverage above 80%
3. Use descriptive commit messages
4. Document public APIs thoroughly
5. Profile performance-critical changes

### Submitting Changes

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all tests pass
5. Submit a pull request with description

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🔗 Related Projects

- [OpenCV](https://opencv.org/) - Computer vision library
- [ONNX](https://onnx.ai/) - Neural network model format
- [GTSRB Dataset](https://www.ini.rub.de/GTSRB/) - German Traffic Sign Recognition Benchmark

## Authors

Created for demonstration of ADAS computer vision pipeline development.

---

**Note**: This is a demonstration project showcasing professional-level C++ development practices for computer vision applications. For production use in safety-critical systems, additional validation, testing, and certification would be required.