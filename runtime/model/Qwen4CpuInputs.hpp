#pragma once

#include "model/WeightMemory.hpp"
#include "ops/CpuInputProjection.hpp"

#include <atomic>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace splash::model {
struct Qwen4ExpLayout;
struct Qwen4ExpWeights;

// Host weights and one conversion workspace shared by the runtimes of a
// loaded model. The weight images are restored before this part. The model
// and its projection objects keep their addresses for this object's lifetime.
class Qwen4CpuInputs final : public WeightMemory, public std::enable_shared_from_this<Qwen4CpuInputs> {
public:
  [[nodiscard]] bool released() const noexcept override { return weights_.empty(); }
  void release() override;
  [[nodiscard]] bool restore(const metal::AllocationAdmission &admit) override;
  [[nodiscard]] uint64_t completedCalls() const noexcept { return calls_.load(std::memory_order_relaxed); }
  [[nodiscard]] uint64_t completedRows() const noexcept { return rows_.load(std::memory_order_relaxed); }
  // Adds the host tail beside the GPU prefix if this is a supported MMA
  // plan and both ranges are CPU-visible; otherwise the caller adds its
  // unmodified GPU projection.
  bool add(metal::CommandGraph &graph, const ops::Linear &linear, const ops::Projection &projection,
           const ops::LinearBuffers &buffers, const ops::LinearPlan &plan);

private:
  friend std::shared_ptr<Qwen4CpuInputs> prepareQwen4CpuInputs(const Qwen4ExpWeights &, const metal::MetalBackend &,
                                                               std::function<bool(uint64_t)>);
  Qwen4CpuInputs(const Qwen4ExpWeights &source, std::function<bool(uint64_t)> headroom);
  std::vector<const ops::Projection *> sources_;
  uint64_t budgetBytes_;
  uint32_t inputSize_, outputSize_;
  std::function<bool(uint64_t)> headroom_;
  std::unordered_map<const ops::Projection *, ops::CpuInputProjection> weights_;
  std::vector<float> input_, output_;
  std::mutex workspace_;
  std::atomic<uint64_t> calls_{0}, rows_{0};
};

// Budget in host memory for all supported weight layers, including possible
// padded output columns, plus a single conversion workspace.
[[nodiscard]] uint64_t qwen4CpuInputBytes(const Qwen4ExpLayout &layout) noexcept;
[[nodiscard]] std::shared_ptr<Qwen4CpuInputs> prepareQwen4CpuInputs(const Qwen4ExpWeights &weights,
                                                                   const metal::MetalBackend &backend,
                                                                   std::function<bool(uint64_t)> hostHeadroom);
} // namespace splash::model
