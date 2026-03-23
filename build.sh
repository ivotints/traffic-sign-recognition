#!/bin/bash

# Build script for traffic sign recognition project

set -e  # Exit on any error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Default values
BUILD_TYPE="Release"
BUILD_TESTS=true
BUILD_DIR="build"
CLEAN_BUILD=false
INSTALL_DEPS=false

print_usage() {
    echo "Usage: $0 [options]"
    echo ""
    echo "Options:"
    echo "  -d, --debug         Build in Debug mode"
    echo "  --no-tests          Skip building tests"
    echo "  --clean             Clean build directory first"
    echo "  --install-deps      Try to install dependencies (Ubuntu/Debian)"
    echo "  --build-dir DIR     Specify build directory (default: build)"
    echo "  -h, --help          Show this help message"
    echo ""
    echo "Examples:"
    echo "  $0                  # Standard release build"
    echo "  $0 --debug          # Debug build with symbols"
    echo "  $0 --clean          # Clean and rebuild"
    echo "  $0 --install-deps   # Install dependencies and build"
}

install_dependencies() {
    echo -e "${YELLOW}Installing dependencies...${NC}"

    if command -v apt-get &> /dev/null; then
        sudo apt-get update
        sudo apt-get install -y \
            build-essential \
            cmake \
            pkg-config \
            libopencv-dev \
            nlohmann-json3-dev \
            libeigen3-dev \
            libgtest-dev \
            python3 \
            python3-pip \
            python3-opencv \
            python3-matplotlib \
            python3-numpy
        echo -e "${GREEN}Dependencies installed successfully${NC}"
    else
        echo -e "${RED}apt-get not found. Please install dependencies manually.${NC}"
        echo "Required packages:"
        echo "  - OpenCV 4.x"
        echo "  - nlohmann/json"
        echo "  - Eigen3 (optional)"
        echo "  - GoogleTest (optional)"
        echo "  - CMake 3.16+"
        exit 1
    fi
}

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -d|--debug)
            BUILD_TYPE="Debug"
            shift
            ;;
        --no-tests)
            BUILD_TESTS=false
            shift
            ;;
        --clean)
            CLEAN_BUILD=true
            shift
            ;;
        --install-deps)
            INSTALL_DEPS=true
            shift
            ;;
        --build-dir)
            BUILD_DIR="$2"
            shift 2
            ;;
        -h|--help)
            print_usage
            exit 0
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            print_usage
            exit 1
            ;;
    esac
done

# Install dependencies if requested
if [ "$INSTALL_DEPS" = true ]; then
    install_dependencies
fi

# Check if we're in the right directory
if [ ! -f "CMakeLists.txt" ]; then
    echo -e "${RED}Error: CMakeLists.txt not found. Are you in the project root?${NC}"
    exit 1
fi

# Clean build directory if requested
if [ "$CLEAN_BUILD" = true ]; then
    echo -e "${YELLOW}Cleaning build directory...${NC}"
    rm -rf "$BUILD_DIR"
fi

# Create build directory
echo -e "${YELLOW}Creating build directory: $BUILD_DIR${NC}"
mkdir -p "$BUILD_DIR"

# Configure with CMake
echo -e "${YELLOW}Configuring project with CMake...${NC}"
cd "$BUILD_DIR"

CMAKE_ARGS=("-DCMAKE_BUILD_TYPE=$BUILD_TYPE")

if [ "$BUILD_TESTS" = false ]; then
    CMAKE_ARGS+=("-DBUILD_TESTING=OFF")
fi

echo "CMake configuration: ${CMAKE_ARGS[*]}"
cmake .. "${CMAKE_ARGS[@]}"

# Build the project
echo -e "${YELLOW}Building project...${NC}"
CORES=$(nproc 2>/dev/null || echo 4)
make -j"$CORES"

# Run tests if built
if [ "$BUILD_TESTS" = true ]; then
    echo -e "${YELLOW}Running tests...${NC}"
    if [ -f "traffic-sign-recognition_tests" ]; then
        ./traffic-sign-recognition_tests
    else
        echo -e "${YELLOW}Tests not built (GoogleTest might not be available)${NC}"
    fi
fi

echo -e "${GREEN}Build completed successfully!${NC}"
echo ""
echo "Executable location: $BUILD_DIR/traffic-sign-recognition"
echo ""
echo "Usage examples:"
echo "  ./$BUILD_DIR/traffic-sign-recognition --help"
echo "  ./$BUILD_DIR/traffic-sign-recognition input.mp4 output.mp4"
echo "  ./$BUILD_DIR/traffic-sign-recognition --debug data/videos/test.mp4"
echo ""

# Make scripts executable
if [ -f "../tools/export_frames.py" ]; then
    chmod +x "../tools/export_frames.py"
fi
if [ -f "../tools/eval.py" ]; then
    chmod +x "../tools/eval.py"
fi
echo "Analysis tools are available in the tools/ directory"