#include "ops/SharedExpertAne.hpp"
#include "StderrLine.hpp"
#include "metal/abi/QuantFormat.h"

#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <sstream>
#include <utility>

namespace splash::ops {
namespace {
using Shared = SharedExpertAne;
using namespace std::chrono_literals;
constexpr auto fp16 = ane::Surface::Element::Float16;
float bf16(uint32_t bits) { return std::bit_cast<float>(bits << 16); }

uint64_t appendWeights(std::vector<uint8_t> &blob, const QuantizedSegment &segment, uint32_t n, uint32_t k) {
  const auto *codes = static_cast<const uint8_t *>(segment.plane0.contents());
  const auto *metadata = static_cast<const uint32_t *>(segment.meta.contents());
  const size_t elements = size_t(n) * k;
  if (!codes || !metadata || segment.formatId != GGUF_FMT_AF8G128 || segment.inputSize != k ||
      segment.outputSize != n || segment.plane0.sizeBytes() < elements || segment.meta.sizeBytes() < elements / 32)
    throw std::invalid_argument("shared expert needs resident AF8G128 planes of the Qwen4-35B shape");
  std::vector<_Float16> weights(elements);
  for (uint32_t row = 0; row < n; ++row)
    for (uint32_t group = 0; group < k / 128; ++group) {
      const auto meta = metadata[quant_tile_index(row, group, k / 128)];
      for (uint32_t j = 0; j < 128; ++j) {
        const uint32_t col = group * 128 + j;
        const auto code = codes[32 * quant_tile_index(row, col / 32, k / 32) + quant_slot(col % 32)];
        weights[size_t(row) * k + col] = _Float16(std::fma(float(code), bf16(meta), bf16(meta >> 16)));
      }
    }
  const uint64_t offset = (blob.size() + 63) & ~uint64_t(63), data = offset + 64;
  blob.resize(offset);
  const auto record = ane::constantBlob(weights);
  blob.insert(blob.end(), record.begin() + ane::kConstantOffset, record.end());
  std::memcpy(blob.data() + offset + 16, &data, sizeof(data));
  return offset;
}

// Row RMS normalization protects small activations against half underflow.
// Gate sees the true scale before SiLU; up and down carry 16/scale through
// the linear part, undone in fp32 by the GPU before rounding to BF16.
std::string source(const BlockMoeWeights &w, const ane::Surface &input, const ane::Surface &scales,
                   const ane::Surface &output, std::vector<uint8_t> &blob) {
  const auto tensor = [](uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    return "tensor<fp16, [" + std::to_string(a) + "," + std::to_string(b) + "," + std::to_string(c) + "," +
           std::to_string(d) + "]>";
  };
  const uint32_t h = Shared::hidden, m = Shared::intermediate, t = Shared::width;
  const std::string flat = tensor(1, 1, h, t), mid = tensor(1, m, 1, t);
  std::ostringstream mil;
  mil << "program(1.3)\n{\nfunc sharedscaled4<ios18>(" << input.bufferType(h,t) << " x, "
      << scales.bufferType(1,t) << " tx) {\n" << tensor(1,1,1,t)
      << " scale = tensor_buffer_to_tensor<ios17>(input = tx);\n" << flat
      << " xt = tensor_buffer_to_tensor<ios17>(input = x);\n" << tensor(1,h,1,t)
      << " x4 = reshape(x = xt, shape = tensor<int32,[4]>([1," << h << ",1," << t << "]));\n";
  const auto conv = [&](const char *name, const char *from, const QuantizedSegment &segment, uint32_t n, uint32_t k) {
    const uint64_t offset = appendWeights(blob, segment, n, k);
    const std::string wt = tensor(n,k,1,1);
    mil << wt << " w" << name << " = const()[name = string(\"w" << name << "\"), val = " << wt
        << "(BLOBFILE(path = string(\"@model_path/weights.bin\"), offset = uint64(" << offset << ")))];\n"
        << tensor(1,n,1,t) << " " << name << " = conv(dilations = tensor<int32,[2]>([1,1]), groups = int32(1), "
        << "pad = tensor<int32,[4]>([0,0,0,0]), pad_type = string(\"valid\"), strides = tensor<int32,[2]>([1,1]), "
        << "weight = w" << name << ", x = " << from << ");\n";
  };
  conv("g0","x4",w.gate.shared,m,h);
  conv("u0","x4",w.up.shared,m,h);
  mil << mid << " g = mul(x = g0, y = scale);\n" << mid << " u = mul(x = u0, y = fp16(0x1p+4));\n"
      << mid << " gh = mul(x = g, y = fp16(0x1p-1));\n" << mid << " th = tanh(x = gh);\n"
      << mid << " tp = add(x = th, y = fp16(0x1p+0));\n" << mid << " silu = mul(x = gh, y = tp);\n"
      << mid << " gu = mul(x = silu, y = u);\n";
  conv("d","gu",w.down.shared,h,m);
  mil << flat << " y = reshape(x = d, shape = tensor<int32,[4]>([1,1," << h << "," << t << "]));\n"
      << output.bufferType(h,t) << " out = tensor_to_tensor_buffer<ios17>(input = y, "
      << "interleave_factors = tensor<uint8,[4]>([1,1,1,1]), strides = tensor<int64,[4]>("
      << output.strides(h) << "));\n} -> (out);\n}\n";
  return mil.str();
}
} // namespace

uint64_t SharedExpertAne::plannedBytes() noexcept {
  return 2 * ane::Surface::bytes(hidden, width, fp16) + ane::Surface::bytes(1, width, fp16) + 16384;
}
uint64_t SharedExpertAne::allocatedBytes() const noexcept {
  return input_.buffer.allocatedBytes() + output_.buffer.allocatedBytes() + scales_.buffer.allocatedBytes() +
         status_.allocatedBytes();
}
SharedExpertAne::SharedExpertAne(metal::MetalBackend &backend, std::span<const BlockMoeWeights *const> layers,
                                 const std::function<bool()> &interrupted)
    : backend_(backend), input_(ane::Surface::create(backend, hidden, width, fp16)),
      scales_(ane::Surface::create(backend, 1, width, fp16)), output_(ane::Surface::create(backend, hidden, width, fp16)),
      status_(backend.allocateBuffer(sizeof(uint32_t), metal::BufferStorage::Shared, "shared-expert-status")),
      handoff_(backend, 2s) {
  for (const auto *layer : layers) {
    std::vector<uint8_t> blob(64);
    blob[0] = 3;
    blob[4] = 2;
    const auto mil = source(*layer, input_, scales_, output_, blob);
    auto program = std::make_unique<ane::Program>(mil, blob, ane::Program::Limits{210s, interrupted});
    const auto procedure = program->procedure("sharedscaled4");
    std::vector<ane::Surface> inputs;
    for (const auto &name : program->inputs(procedure)) {
      if (name == "x") inputs.push_back(input_);
      else if (name == "tx") inputs.push_back(scales_);
      else throw std::runtime_error("unexpected shared-expert ANE input " + name);
    }
    auto binding = program->bind(procedure, inputs, output_);
    layers_.push_back({std::move(program), std::move(binding)});
  }
}
void SharedExpertAne::begin() {
  jobs_.clear();
  enabled_ = !released_ && !handoff_.retired();
  *static_cast<uint32_t *>(status_.contents()) = 0;
}
bool SharedExpertAne::takes(const MoePlan &plan, const MoeBuffers &buffers, uint32_t layer) const {
  return enabled_ && layer < layers_.size() && !buffers.lanes && !plan.narrow() && !plan.configuration().int8Passes &&
         plan.configuration().ggufTile == MoeGgufTile::Mma && plan.rows() >= 1024 && plan.rows() <= width &&
         plan.shape().hiddenSize == hidden && plan.shape().expertIntermediateSize == intermediate &&
         plan.shape().sharedSlices == 1 && plan.shape().sharedGate;
}
void SharedExpertAne::add(metal::CommandGraph &graph, const MoePlan &plan, const MoeBuffers &buffers, uint32_t layer,
                          const std::function<void()> &routed) {
  const MoeSharedAneParams params{plan.rows(), hidden, width, plan.tileRows(), plan.shape().routesPerToken()};
  graph.add("moe_shared_ane_scale", {buffers.input, scales_.buffer, buffers.scratch.tileCount, status_},
            params, {width, 1, 1}, {32, 1, 1});
  graph.add("moe_shared_ane_pack", {buffers.input, scales_.buffer, input_.buffer, status_},
            params, {width / 32, hidden / 32, 1}, {32, 8, 1});
  Job job{layer, handoff_.next(), handoff_.next()};
  jobs_.push_back(job);
  graph.signal(handoff_.event(), job.ready);
  routed();
  graph.wait(handoff_.event(), job.done);
  graph.add("moe_shared_ane_join", {output_.buffer, scales_.buffer, buffers.scratch.routeRows,
                                    buffers.scratch.expertOutput, status_},
            params, {(plan.rows() + 31) / 32, hidden / 32, 1}, {32, 8, 1});
}
metal::CommandTicket SharedExpertAne::commit(const metal::CommandGraph &graph, metal::CommandCompletion completion) {
  enabled_ = false;
  metal::CommandTicket ticket;
  try {
    ticket = backend_.submitCommandAsync(graph.command(), std::move(completion));
  } catch (...) {
    if (!jobs_.empty()) handoff_.cancel("its Metal command could not be submitted");
    jobs_.clear();
    throw;
  }
  for (const auto &job : jobs_)
    handoff_.queue(job.ready, job.done, [&](const auto &event, uint64_t ready, uint64_t done, auto report) {
      const auto &layer = layers_.at(job.layer);
      layer.program->enqueue(layer.binding, event, ready, done, std::move(report));
    });
  return ticket;
}
bool SharedExpertAne::finish() {
  if (jobs_.empty()) return true;
  const auto count = jobs_.size();
  jobs_.clear();
  const bool success = handoff_.finish().has_value();
  if (success && *static_cast<uint32_t *>(status_.contents())) handoff_.retire("invalid pack, tile count or output");
  if (handoff_.retired()) {
    ++reruns_;
    writeStderrLine("shared-expert-ane GPU replay " + std::to_string(reruns_) + ": " + handoff_.reason());
    return false;
  }
  evaluations_ += count;
  writeStderrLine("shared-expert-ane evaluations=" + std::to_string(evaluations_) + " reruns=" + std::to_string(reruns_));
  return true;
}
bool SharedExpertAne::release() {
  if (released_ || !handoff_.idle()) return false;
  try {
    for (auto &layer : layers_) layer.program->unload({10s, {}});
    released_ = true;
    return true;
  } catch (const std::exception &e) {
    handoff_.retire(e.what());
    return false;
  }
}
void SharedExpertAne::restore() {
  if (!released_ || handoff_.retired()) return;
  try {
    for (auto &layer : layers_) layer.program->load({10s, {}});
    released_ = false;
  } catch (const std::exception &e) {
    handoff_.retire(e.what());
    writeStderrLine("shared-expert-ane GPU fallback after restore: " + handoff_.reason());
  }
}
} // namespace splash::ops
