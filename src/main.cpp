#include "pipeline/TrafficSignPipeline.hpp"
#include "utils/Logger.hpp"
#include "utils/Geometry.hpp"
#include <opencv2/opencv.hpp>
#include <iostream>
#include <string>
#include <filesystem>

using namespace traffic_sign_recognition;
namespace fs = std::filesystem;

void printUsage(const char* program_name) {
    std::cout << "Traffic Sign Recognition - ADAS Pipeline\n";
    std::cout << "=========================================\n\n";
    std::cout << "Usage: " << program_name << " [OPTIONS] <input_path> [output_path]\n\n";
    std::cout << "Arguments:\n";
    std::cout << "  input_path      Path to input video file or image directory\n";
    std::cout << "  output_path     Path for output video/images (optional)\n\n";
    std::cout << "Options:\n";
    std::cout << "  -h, --help      Show this help message\n";
    std::cout << "  -d, --debug     Enable debug mode with verbose logging\n";
    std::cout << "  -c, --config    Path to configuration file (JSON)\n";
    std::cout << "  --no-video      Disable video output (JSON only)\n";
    std::cout << "  --no-json       Disable JSON output\n";
    std::cout << "  --model <path>  Path to ONNX model for classification\n";
    std::cout << "  --threshold <f> Detection confidence threshold (0.0-1.0)\n";
    std::cout << "  --window <n>    Temporal filtering window size\n\n";
    std::cout << "Examples:\n";
    std::cout << "  " << program_name << " input.mp4 output.mp4\n";
    std::cout << "  " << program_name << " --debug --model model.onnx input.mp4\n";
    std::cout << "  " << program_name << " images/ output_images/\n\n";
    std::cout << "Supported formats:\n";
    std::cout << "  Video: MP4, AVI, MOV, MKV\n";
    std::cout << "  Images: JPG, PNG, BMP, TIFF\n";
}

PipelineConfig parseCommandLine(int argc, char* argv[], std::string& input_path, std::string& output_path) {
    PipelineConfig config;
    bool help_requested = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];

        if (arg == "-h" || arg == "--help") {
            help_requested = true;
        } else if (arg == "-d" || arg == "--debug") {
            config.debug_mode = true;
            Logger::getInstance().setLogLevel(LogLevel::DEBUG);
        } else if (arg == "--no-video") {
            config.enable_video_overlay = false;
        } else if (arg == "--no-json") {
            config.enable_json_logging = false;
        } else if (arg == "--model" && i + 1 < argc) {
            config.model_path = argv[++i];
        } else if (arg == "--threshold" && i + 1 < argc) {
            config.classification_threshold = std::stof(argv[++i]);
        } else if (arg == "--window" && i + 1 < argc) {
            config.temporal_window_size = std::stoi(argv[++i]);
        } else if (arg == "-c" || arg == "--config") {
            // TODO: Implement config file loading
            LOG_WARNING("Configuration file loading not implemented yet");
        } else if (arg[0] != '-') {
            // Positional argument
            if (input_path.empty()) {
                input_path = arg;
            } else if (output_path.empty()) {
                output_path = arg;
            }
        } else {
            std::cerr << "Unknown option: " << arg << std::endl;
            help_requested = true;
        }
    }

    if (help_requested || input_path.empty()) {
        printUsage(argv[0]);
        exit(help_requested ? 0 : 1);
    }

    return config;
}

bool isVideoFile(const std::string& path) {
    std::string ext = fs::path(path).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    return ext == ".mp4" || ext == ".avi" || ext == ".mov" || ext == ".mkv" || ext == ".webm";
}

bool isImageFile(const std::string& path) {
    std::string ext = fs::path(path).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    return ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp" || ext == ".tiff";
}

std::string generateOutputPath(const std::string& input_path, const std::string& suffix = "_output") {
    fs::path input(input_path);

    if (fs::is_regular_file(input)) {
        // For files, add suffix before extension
        std::string stem = input.stem().string();
        std::string extension = input.extension().string();
        return (input.parent_path() / (stem + suffix + extension)).string();
    } else if (fs::is_directory(input)) {
        // For directories, add suffix to directory name
        return input.string() + suffix;
    }

    return input_path + suffix;
}

int main(int argc, char* argv[]) {
    std::string input_path, output_path;

    // Initialize logger
    Logger::getInstance().setLogLevel(LogLevel::INFO);
    Logger::getInstance().enableConsoleOutput(true);

    LOG_INFO("Traffic Sign Recognition Pipeline v1.0.0");
    LOG_INFO("==========================================");

    try {
        // Parse command line arguments
        PipelineConfig config = parseCommandLine(argc, argv, input_path, output_path);

        // Generate output path if not provided
        if (output_path.empty() && config.enable_video_overlay) {
            output_path = generateOutputPath(input_path);
            LOG_INFO_F("Generated output path: %s", output_path.c_str());
        }

        // Set output paths in config
        config.output_video_path = output_path;
        config.output_json_path = fs::path(output_path).parent_path() / "detections.json";

        if (config.debug_mode) {
            config.save_debug_images = true;
            config.debug_output_dir = "debug_output/";
        }

        // Validate input path
        if (!fs::exists(input_path)) {
            LOG_ERROR_F("Input path does not exist: %s", input_path.c_str());
            return 1;
        }

        LOG_INFO_F("Input: %s", input_path.c_str());
        if (!output_path.empty()) {
            LOG_INFO_F("Output: %s", output_path.c_str());
        }

        // Create and initialize pipeline
        TrafficSignPipeline pipeline(config);

        if (!pipeline.initialize()) {
            LOG_ERROR("Failed to initialize pipeline");
            return 1;
        }

        LOG_INFO("Pipeline initialized successfully");

        // Process input based on type
        bool success = false;
        auto start_time = std::chrono::high_resolution_clock::now();

        if (fs::is_regular_file(input_path) && isVideoFile(input_path)) {
            LOG_INFO("Processing video file...");
            success = pipeline.processVideo(input_path, output_path);
        } else if (fs::is_directory(input_path)) {
            LOG_INFO("Processing image directory...");
            success = pipeline.processImageDirectory(input_path, output_path);
        } else {
            LOG_ERROR("Unsupported input format. Expected video file or image directory.");
            return 1;
        }

        auto end_time = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);

        if (success) {
            LOG_INFO_F("Processing completed in %ld ms", duration.count());

            // Finalize and save results
            if (pipeline.finalize()) {
                LOG_INFO("Results saved successfully");

                // Print statistics
                std::string stats = pipeline.getStatistics();
                LOG_INFO_F("Processing statistics:\n%s", stats.c_str());
            } else {
                LOG_WARNING("Failed to finalize results");
            }
        } else {
            LOG_ERROR("Processing failed");
            return 1;
        }

    } catch (const cv::Exception& e) {
        LOG_ERROR_F("OpenCV error: %s", e.what());
        return 1;
    } catch (const std::exception& e) {
        LOG_ERROR_F("Error: %s", e.what());
        return 1;
    } catch (...) {
        LOG_ERROR("Unknown error occurred");
        return 1;
    }

    LOG_INFO("Application finished successfully");
    return 0;
}