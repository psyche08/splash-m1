#pragma once
// Round 6 measurement only (this worktree): host clock stamps as JSON lines, and the switches the
// decode measurement shares between the runtime and the backend.

#include <time.h>
#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <mutex>
#include <string>
#include <utility>

namespace splash::r6 {

// The clock of AwakeClock and of Metal's GPU timestamps, in seconds.
[[nodiscard]] inline double now() noexcept { return static_cast<double>(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)) * 1e-9; }

[[nodiscard]] inline std::FILE *hostLog() noexcept {
  static std::FILE *const file = [] {
    const char *path = std::getenv("SPLASH_R6_HOST_LOG");
    return path && *path ? std::fopen(path, "a") : static_cast<std::FILE *>(nullptr);
  }();
  return file;
}

inline void line(const char *event, std::initializer_list<std::pair<const char *, double>> values) noexcept {
  std::FILE *file = hostLog();
  if (!file) return;
  std::string text = std::string("{\"ev\":\"") + event + "\"";
  char number[64];
  for (const auto &[name, value] : values) {
    std::snprintf(number, sizeof number, "%.7f", value);
    text += std::string(",\"") + name + "\":" + number;
  }
  text += "}\n";
  static std::mutex mutex;
  const std::lock_guard hold(mutex);
  std::fwrite(text.data(), 1, text.size(), file);
  std::fflush(file);
}

// The command the engine's thread is submitting (1: a decode cycle, else 0) and the cycle's number, which the
// backend reads as it encodes: commands never overlap.
inline std::atomic<int> commandKind{0};
inline std::atomic<uint64_t> cycle{0};

// Whether the session's switch file exists (SPLASH_R6_FLAG): once seen, for good; with no such variable, yes.
[[nodiscard]] inline bool armed() noexcept {
  static const char *const path = std::getenv("SPLASH_R6_FLAG");
  static std::atomic<bool> seen{false};
  if (!path || !*path) return true;
  if (seen.load(std::memory_order_relaxed)) return true;
  if (access(path, F_OK) != 0) return false;
  seen.store(true, std::memory_order_relaxed);
  return true;
}

// SPLASH_R6_PLAIN: the rows a lane of plain decode steps, 0 for none.
[[nodiscard]] inline int plainRows() noexcept {
  static const int rows = [] {
    const char *value = std::getenv("SPLASH_R6_PLAIN");
    return value && *value ? std::atoi(value) : 0;
  }();
  return rows;
}

// SPLASH_R6_NO_LAYER_BREAK=1: a decode cycle's target part keeps its layers in one command buffer, where
// Apple7/8 end a buffer after every layer (QwenTarget::addPrefillLayers). The runtime raises buildingDecode
// while it builds a decode cycle's target part; prefill graphs keep their breaks.
inline std::atomic<bool> buildingDecode{false};
[[nodiscard]] inline bool noLayerBreak() noexcept {
  static const bool off = [] {
    const char *value = std::getenv("SPLASH_R6_NO_LAYER_BREAK");
    return value && *value == '1';
  }();
  return off && buildingDecode.load(std::memory_order_relaxed);
}

} // namespace splash::r6
