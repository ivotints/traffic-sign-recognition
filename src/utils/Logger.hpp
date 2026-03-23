#pragma once

#include <iostream>
#include <fstream>
#include <string>
#include <memory>
#include <chrono>
#include <mutex>
#include <cstdio>

namespace traffic_sign_recognition {

/**
 * @brief Log levels for different types of messages
 */
enum class LogLevel {
    DEBUG = 0,
    INFO = 1,
    WARNING = 2,
    ERROR = 3
};

/**
 * @brief Thread-safe logger class for the traffic sign recognition pipeline
 */
class Logger {
public:
    static Logger& getInstance();

    void setLogLevel(LogLevel level);
    void setOutputFile(const std::string& filename);
    void enableConsoleOutput(bool enable);

    void debug(const std::string& message);
    void info(const std::string& message);
    void warning(const std::string& message);
    void error(const std::string& message);

    template<typename... Args>
    void debug(const std::string& format, Args... args) {
        log(LogLevel::DEBUG, format, args...);
    }

    template<typename... Args>
    void info(const std::string& format, Args... args) {
        log(LogLevel::INFO, format, args...);
    }

    template<typename... Args>
    void warning(const std::string& format, Args... args) {
        log(LogLevel::WARNING, format, args...);
    }

    template<typename... Args>
    void error(const std::string& format, Args... args) {
        log(LogLevel::ERROR, format, args...);
    }

private:
    Logger() = default;
    ~Logger() = default;
    Logger(const Logger&) = delete;
    Logger& operator=(const Logger&) = delete;

    void log(LogLevel level, const std::string& message);

    template<typename... Args>
    void log(LogLevel level, const std::string& format, Args... args) {
        if (level < min_log_level_) {
            return;
        }

        // Simple format string implementation
        char buffer[1024];
        std::snprintf(buffer, sizeof(buffer), format.c_str(), args...);
        log(level, std::string(buffer));
    }

    std::string getCurrentTimestamp() const;
    std::string levelToString(LogLevel level) const;

    LogLevel min_log_level_ = LogLevel::INFO;
    std::unique_ptr<std::ofstream> file_stream_;
    bool console_output_enabled_ = true;
    std::mutex mutex_;
};

// Convenient macros for logging
#define LOG_DEBUG(msg) Logger::getInstance().debug(msg)
#define LOG_INFO(msg) Logger::getInstance().info(msg)
#define LOG_WARNING(msg) Logger::getInstance().warning(msg)
#define LOG_ERROR(msg) Logger::getInstance().error(msg)

#define LOG_DEBUG_F(fmt, ...) Logger::getInstance().debug(fmt, __VA_ARGS__)
#define LOG_INFO_F(fmt, ...) Logger::getInstance().info(fmt, __VA_ARGS__)
#define LOG_WARNING_F(fmt, ...) Logger::getInstance().warning(fmt, __VA_ARGS__)
#define LOG_ERROR_F(fmt, ...) Logger::getInstance().error(fmt, __VA_ARGS__)

} // namespace traffic_sign_recognition