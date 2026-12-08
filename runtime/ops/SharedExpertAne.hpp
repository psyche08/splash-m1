#pragma once

#include "ane/Handoff.hpp"
#include "ane/Program.hpp"
#include "ops/MoE.hpp"

namespace splash::ops {

// One resident, scaled FP16 program per shared expert and one set of surfaces.
// A job's GPU join precedes the next pack, including across layer boundaries.
class SharedExpertAne final {
public:
  static constexpr uint32_t hidden = 2048, intermediate = 512, width = 2048;
  [[nodiscard]] static uint64_t plannedBytes() noexcept;
  SharedExpertAne(metal::MetalBackend &backend, std::span<const BlockMoeWeights *const> layers,
                  const std::function<bool()> &interrupted);
  [[nodiscard]] uint64_t allocatedBytes() const noexcept;
  [[nodiscard]] uint64_t evaluations() const noexcept { return evaluations_; }
  [[nodiscard]] uint64_t reruns() const noexcept { return reruns_; }

  // Only a fresh full-model prefill can be replayed from its input after a
  // failed handoff. Smaller chunks, streamed experts and decode keep GPU tiles.
  void begin();
  [[nodiscard]] bool takes(const MoePlan &plan, const MoeBuffers &buffers, uint32_t layer) const;
  void add(metal::CommandGraph &graph, const MoePlan &plan, const MoeBuffers &buffers, uint32_t layer,
           const std::function<void()> &routed);
  [[nodiscard]] metal::CommandTicket commit(const metal::CommandGraph &graph, metal::CommandCompletion completion);
  [[nodiscard]] bool finish();
  [[nodiscard]] bool release();
  void restore();

private:
  struct Layer {
    std::unique_ptr<ane::Program> program;
    ane::Program::Binding binding;
  };
  struct Job { uint32_t layer; uint64_t ready, done; };
  metal::MetalBackend &backend_;
  ane::Surface input_, scales_, output_;
  metal::MetalBuffer status_;
  std::vector<Layer> layers_;
  std::vector<Job> jobs_;
  uint64_t evaluations_ = 0, reruns_ = 0;
  bool enabled_ = false, released_ = false;
  // Destroy first, before unloading its programs.
  ane::Handoff handoff_;
};
} // namespace splash::ops
