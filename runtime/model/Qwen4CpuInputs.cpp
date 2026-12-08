#include "model/Qwen4CpuInputs.hpp"

#include "model/Qwen4Exp.hpp"

#include <cstdio>
#include <new>

namespace splash::model {
namespace {
const ops::Projection &inputProjection(const Qwen4ExpLayerWeights &layer) {
  return std::visit([](const auto &mixer) -> const ops::Projection & { return mixer.inputProjection; }, layer.mixer);
}
} // namespace

uint64_t qwen4CpuInputBytes(const Qwen4ExpLayout &layout) noexcept {
  const auto base = layout.weightLayout();
  if (base.layers != kQwen4_35BLayout.layers || base.hiddenSize != kQwen4_35BLayout.hiddenSize ||
      base.packedGdnWidth != kQwen4_35BLayout.packedGdnWidth || base.packedFullWidth != kQwen4_35BLayout.packedFullWidth ||
      base.fullAttentionPeriod != kQwen4_35BLayout.fullAttentionPeriod) return 0;
  const uint32_t attention = base.attentionLayerCount();
  const uint64_t columns = uint64_t{attention} * base.packedFullWidth +
                           uint64_t{base.layers - attention} * base.packedGdnWidth;
  const uint64_t workspace = uint64_t{ops::CpuInputProjection::maxRows} *
                             (base.hiddenSize + std::max(base.packedGdnWidth, base.packedFullWidth));
  return sizeof(float) * (columns * base.hiddenSize + workspace);
}

std::shared_ptr<Qwen4CpuInputs> prepareQwen4CpuInputs(const Qwen4ExpWeights &weights,
                                                      const metal::MetalBackend &backend,
                                                      std::function<bool(uint64_t)> hostHeadroom) {
  const auto &caps = backend.capabilities();
  const auto layout = weights.layout.weightLayout();
  if (!qwen4CpuInputBytes(layout) || (caps.appleGpuFamily != 7 && caps.appleGpuFamily != 8) ||
      !caps.hasUnifiedMemory || weights.layers.size() != layout.layers) {
    std::fprintf(stderr, "CPU input projections unavailable for this device or model; using GPU\n");
    return {};
  }
  for (size_t i = 0; i < weights.layers.size(); ++i) {
    const auto &p = inputProjection(weights.layers[i]);
    const auto width = layout.isFullAttentionLayer(i) ? layout.packedFullWidth : layout.packedGdnWidth;
    if (p.inputSize != layout.hiddenSize || p.outputSize != width || !ops::CpuInputProjection::supports(p)) {
      std::fprintf(stderr, "CPU input projections unavailable for layer %zu weight format or storage; using GPU\n", i);
      return {};
    }
  }
  try {
    auto result = std::shared_ptr<Qwen4CpuInputs>(new Qwen4CpuInputs(weights, std::move(hostHeadroom)));
    (void)result->restore(metal::admittedWithin);
    return result;
  } catch (const metal::MetalAllocationError &error) {
    std::fprintf(stderr, "CPU input projections unavailable: %s; using GPU\n", error.what());
  } catch (const std::bad_alloc &) {
    std::fprintf(stderr, "CPU input projections unavailable under memory pressure; using GPU\n");
  }
  return {};
}

Qwen4CpuInputs::Qwen4CpuInputs(const Qwen4ExpWeights &source, std::function<bool(uint64_t)> headroom)
    : budgetBytes_(qwen4CpuInputBytes(source.layout)), inputSize_(source.layout.hiddenSize),
      outputSize_(std::max(source.layout.packedGdnWidth, source.layout.packedFullWidth)),
      headroom_(std::move(headroom)) {
  for (const auto &layer : source.layers) sources_.push_back(&inputProjection(layer));
}

void Qwen4CpuInputs::release() {
  weights_.clear();
  std::vector<float>().swap(input_);
  std::vector<float>().swap(output_);
}

bool Qwen4CpuInputs::restore(const metal::AllocationAdmission &admit) {
  if (!released()) return true;
  try {
    // The governor already counts these host bytes for the life of this
    // engine; admitting them twice would falsely exhaust its Metal budget.
    const auto allocation = admit(0, [&] {
      if (!headroom_(budgetBytes_))
        throw metal::MetalAllocationError("CPU input projections exceed host headroom",
                                          metal::AllocationFailure::HostPressure);
      input_.resize(size_t{ops::CpuInputProjection::maxRows} * inputSize_);
      output_.resize(size_t{ops::CpuInputProjection::maxRows} * outputSize_);
      for (const auto *p : sources_) weights_.emplace(p, ops::CpuInputProjection::prepare(*p));
    });
    if (!allocation)
      throw metal::MetalAllocationError("could not restore CPU input projection weights", allocation.failure);
  } catch (const std::bad_alloc &) {
    release();
    throw metal::MetalAllocationError("could not allocate CPU input projection weights",
                                     metal::AllocationFailure::HostPressure);
  } catch (...) {
    release();
    throw;
  }
  return true;
}

bool Qwen4CpuInputs::add(metal::CommandGraph &graph, const ops::Linear &linear, const ops::Projection &p,
                         const ops::LinearBuffers &b, const ops::LinearPlan &plan) {
  if (!weights_.contains(&p)) return false;
  return ops::CpuInputProjection::addSplit(graph, linear, p, b, plan,
      [self = shared_from_this(), key = &p](uint32_t tail, const metal::MetalBuffer &x, const metal::MetalBuffer &y) {
    // The same model may have several runtimes. A workspace belongs to one
    // evaluation at a time; the result is already in the caller's own arena.
    std::scoped_lock lock(self->workspace_);
    self->weights_.at(key).evaluate(tail,
        {static_cast<const uint16_t *>(x.contents()), x.sizeBytes() / sizeof(uint16_t)},
        {static_cast<uint16_t *>(y.contents()), y.sizeBytes() / sizeof(uint16_t)}, self->input_, self->output_);
    self->rows_.fetch_add(tail, std::memory_order_relaxed);
    if (!self->calls_.fetch_add(1, std::memory_order_relaxed))
      std::fprintf(stderr, "CPU input projection completed %u rows of %u outputs\n", tail, key->outputSize);
  });
}
} // namespace splash::model
