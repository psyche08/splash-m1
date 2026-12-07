#pragma once
// Round 6 measurement only (this worktree): host clock stamps as JSON lines.

#include <time.h>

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

} // namespace splash::r6
