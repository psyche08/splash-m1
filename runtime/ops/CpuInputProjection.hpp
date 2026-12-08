#pragma once

#include "ops/Linear.hpp"

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace splash::ops {

// A copy of an affine input projection at the precision of the Apple7/8 MMA
// tile. The CPU multiplies widened bf16 inputs by fp32 copies of the tile's
// half-rounded weights. Accumulation order can differ from the GPU's.
class CpuInputProjection final {
public:
  static constexpr uint32_t maxRows = 256;
  // One eighth of a long chunk, rounded down to 64-row tiles. Short chunks
  // and decode retain the GPU path. Allocation and the split do not depend
  // on earlier requests or measurements made while serving.
  static constexpr uint32_t share(uint32_t rows) noexcept {
    return rows < 1024 ? 0 : std::min(maxRows, (rows / 512) * 64);
  }
  [[nodiscard]] static bool supports(const Projection &weights) noexcept;
  [[nodiscard]] static CpuInputProjection prepare(const Projection &weights);
  using HostRows = std::function<void(uint32_t, const metal::MetalBuffer &, const metal::MetalBuffer &)>;
  // The CPU producer's exact tail views and the GPU's prefix inhabit
  // disjoint cache lines. The following dispatches see both producers.
  static bool addSplit(metal::CommandGraph &graph, const Linear &linear, const Projection &weights,
                       const LinearBuffers &buffers, const LinearPlan &plan, HostRows evaluateTail);
  void evaluate(uint32_t rows, std::span<const uint16_t> input, std::span<uint16_t> output,
                std::span<float> inputScratch, std::span<float> outputScratch) const;

private:
  uint32_t inputs_ = 0, columns_ = 0, stride_ = 0;
  std::vector<float> weights_;
};

} // namespace splash::ops
