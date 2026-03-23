cmake_minimum_required(VERSION 3.16)
project(traffic-sign-recognition VERSION 1.0.0 LANGUAGES CXX)

# Set C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Set build type if not specified
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Compiler specific options
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    set(CMAKE_CXX_FLAGS_DEBUG "-g -O0 -Wall -Wextra")
    set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG -march=native")
endif()

# Find required packages
find_package(OpenCV REQUIRED)
find_package(PkgConfig REQUIRED)

# Check for nlohmann/json
find_package(nlohmann_json QUIET)
if(NOT nlohmann_json_FOUND)
    message(STATUS "nlohmann/json not found via find_package, trying pkg-config")
    pkg_check_modules(NLOHMANN_JSON REQUIRED nlohmann_json)
endif()

# Optional: Eigen3 for advanced geometry operations
find_package(Eigen3 QUIET)

# Source files
set(SRC_DIR ${CMAKE_SOURCE_DIR}/src)
set(SOURCES
    ${SRC_DIR}/main.cpp
    ${SRC_DIR}/detector/SignDetector.cpp
    ${SRC_DIR}/classifier/SignClassifier.cpp
    ${SRC_DIR}/tracking/SignTracker.cpp
    ${SRC_DIR}/postprocess/TemporalFilter.cpp
    ${SRC_DIR}/utils/Logger.cpp
    ${SRC_DIR}/utils/Geometry.cpp
    ${SRC_DIR}/utils/JsonWriter.cpp
    ${SRC_DIR}/pipeline/TrafficSignPipeline.cpp
)

# Create executable
add_executable(${PROJECT_NAME} ${SOURCES})

# Include directories
target_include_directories(${PROJECT_NAME} PRIVATE
    ${SRC_DIR}
    ${OpenCV_INCLUDE_DIRS}
)

# Link libraries - use only core OpenCV modules to avoid dependency issues
target_link_libraries(${PROJECT_NAME}
    opencv_core
    opencv_imgproc
    opencv_imgcodecs
    opencv_highgui
    opencv_videoio
    opencv_dnn
    opencv_calib3d
    opencv_flann
    opencv_features2d
    opencv_objdetect
    opencv_video
)

# Link nlohmann_json
if(nlohmann_json_FOUND)
    target_link_libraries(${PROJECT_NAME} nlohmann_json::nlohmann_json)
else()
    target_include_directories(${PROJECT_NAME} PRIVATE ${NLOHMANN_JSON_INCLUDE_DIRS})
    target_link_libraries(${PROJECT_NAME} ${NLOHMANN_JSON_LIBRARIES})
endif()

# Link Eigen3 if available
if(Eigen3_FOUND)
    target_link_libraries(${PROJECT_NAME} Eigen3::Eigen)
    target_compile_definitions(${PROJECT_NAME} PRIVATE USE_EIGEN)
endif()

# Testing
enable_testing()

# Find Google Test
find_package(GTest QUIET)
if(GTest_FOUND)
    # Test sources
    set(TEST_SOURCES
        tests/test_detector.cpp
        tests/test_tracker.cpp
        tests/test_filter.cpp
        tests/test_classifier.cpp
        tests/test_pipeline.cpp
    )

    # Create test library with all sources except main.cpp
    set(LIB_SOURCES ${SOURCES})
    list(REMOVE_ITEM LIB_SOURCES ${SRC_DIR}/main.cpp)

    add_library(${PROJECT_NAME}_lib STATIC ${LIB_SOURCES})
    target_include_directories(${PROJECT_NAME}_lib PUBLIC ${SRC_DIR})
    target_link_libraries(${PROJECT_NAME}_lib
        opencv_core
        opencv_imgproc
        opencv_imgcodecs
        opencv_highgui
        opencv_videoio
        opencv_dnn
        opencv_calib3d
        opencv_flann
        opencv_features2d
        opencv_objdetect
        opencv_video
    )

    if(nlohmann_json_FOUND)
        target_link_libraries(${PROJECT_NAME}_lib nlohmann_json::nlohmann_json)
    else()
        target_include_directories(${PROJECT_NAME}_lib PRIVATE ${NLOHMANN_JSON_INCLUDE_DIRS})
        target_link_libraries(${PROJECT_NAME}_lib ${NLOHMANN_JSON_LIBRARIES})
    endif()

    if(Eigen3_FOUND)
        target_link_libraries(${PROJECT_NAME}_lib Eigen3::Eigen)
        target_compile_definitions(${PROJECT_NAME}_lib PRIVATE USE_EIGEN)
    endif()

    # Create test executable
    add_executable(${PROJECT_NAME}_tests ${TEST_SOURCES})
    target_link_libraries(${PROJECT_NAME}_tests
        ${PROJECT_NAME}_lib
        GTest::gtest_main
        GTest::gtest
        opencv_core
        opencv_imgproc
        opencv_imgcodecs
        opencv_highgui
        opencv_videoio
        opencv_dnn
        opencv_calib3d
        opencv_flann
        opencv_features2d
        opencv_objdetect
        opencv_video
    )

    # Add test
    add_test(NAME ${PROJECT_NAME}_unit_tests COMMAND ${PROJECT_NAME}_tests)
else()
    message(WARNING "Google Test not found, unit tests will not be built")
endif()

# Installation
install(TARGETS ${PROJECT_NAME} DESTINATION bin)

# Print configuration summary
message(STATUS "")
message(STATUS "Configuration Summary:")
message(STATUS "  Project: ${PROJECT_NAME} v${PROJECT_VERSION}")
message(STATUS "  Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "  C++ standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "  OpenCV version: ${OpenCV_VERSION}")
message(STATUS "  OpenCV libraries: ${OpenCV_LIBS}")
if(nlohmann_json_FOUND)
    message(STATUS "  nlohmann/json: Found")
else()
    message(STATUS "  nlohmann/json: Found via pkg-config")
endif()
if(Eigen3_FOUND)
    message(STATUS "  Eigen3: Found")
else()
    message(STATUS "  Eigen3: Not found (optional)")
endif()
if(GTest_FOUND)
    message(STATUS "  GTest: Found - Tests enabled")
else()
    message(STATUS "  GTest: Not found - Tests disabled")
endif()
message(STATUS "")