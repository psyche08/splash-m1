#pragma once

#include "ops/MoE.hpp"

#include <string>

namespace splash::ops {

// The serving process selects its profile once, before creating a target.
// "trace" observes route counts only. A group3/ prefix packs same-capacity
// entries of one layer together. Each entry is layer:expert:rows.
// SPLASH_MOE_ANE_TIMING=1 in its environment, read with the profile, turns the
// timing probes of the hot layers on.
class HotExperts final {
public:
  static void configure(std::string profile);
  static const std::string &profile();
  // With the timing probes on, writes a completed prefill command's
  // moe-ane-timing line: its times, and the parts of its hot layers.
  static void report(const metal::CommandTiming &command);
  static std::unique_ptr<HotExperts> create(metal::MetalBackend &backend, uint32_t layers, uint32_t experts);
  ~HotExperts();
  uint64_t completedRows() const;
  uint64_t completedEvaluations() const;
  bool takes(uint32_t layer) const;
  // Immediately after the grouping of a step whose every route has its
  // grouped row: partition whole tiles, preserving first_row, beside the
  // gather, run the cold passes beside the ANE, and replay failed hot tiles on
  // Metal. `gather` adds the step's gather: over the tiles, or with true the
  // one that uses neither the tiles nor their count, which the partition
  // writes. A layer left to the GPU gathers over the tiles ahead of its passes.
  void add(metal::CommandGraph &graph, uint32_t layer, const MoeBuffers &buffers, const BlockMoeWeights &weights,
           const MoePlan &plan, const std::function<void(bool)> &gather, const std::function<void(uint32_t)> &passes);

private:
  struct Impl;
  explicit HotExperts(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};
} // namespace splash::ops
