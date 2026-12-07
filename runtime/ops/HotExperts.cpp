#include "ops/HotExperts.hpp"
#include "ane/Program.hpp"
#include "metal/abi/QuantFormat.h"

#include <algorithm>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <future>
#include <map>
#include <optional>
#include <sstream>

namespace splash::ops {
namespace {
struct HotExpertSpec {
  uint32_t layer, expert, rows;
};
std::string selection;
constexpr std::string_view groupedPrefix = "group3/";
std::vector<HotExpertSpec> parse(std::string_view text) {
  std::vector<HotExpertSpec> specs;
  if (text.empty() || text == "trace")
    return specs;
  if (text.starts_with(groupedPrefix)) {
    text.remove_prefix(groupedPrefix.size());
    if (text.empty())
      throw std::invalid_argument("group3/ requires expert entries");
  }
  while (!text.empty()) {
    HotExpertSpec s{};
    for (uint32_t *field : {&s.layer, &s.expert, &s.rows}) {
      auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), *field);
      if (error != std::errc{})
        throw std::invalid_argument("expected layer:expert:capacity");
      text.remove_prefix(end - text.data());
      if (field != &s.rows) {
        if (!text.starts_with(':'))
          throw std::invalid_argument("expected ':' in hot-expert profile");
        text.remove_prefix(1);
      }
    }
    if (s.rows != 32 && s.rows != 64 && s.rows != 128)
      throw std::invalid_argument("expert capacity must be 32, 64 or 128");
    for (const auto &prior : specs)
      if (prior.layer == s.layer && prior.expert == s.expert)
        throw std::invalid_argument("duplicate hot expert");
    specs.push_back(s);
    if (text.empty())
      break;
    if (!text.starts_with(',') || text.size() == 1)
      throw std::invalid_argument("expected another expert after ','");
    text.remove_prefix(1);
  }
  return specs;
}

float fromBf16(uint16_t x) { return std::bit_cast<float>(uint32_t{x} << 16); }
uint16_t toBf16(float x) {
  const uint32_t bits = std::bit_cast<uint32_t>(x);
  return (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
}

// The AF4G64 layout written by the Splash loader (QuantFormat.h). Read the
// live checkpoint, including its per-expert scale, so a profile holds IDs only.
std::vector<_Float16> unpack(const QuantizedSegment &s, uint32_t expert, uint32_t outputs, float gain) {
  auto codes = static_cast<const uint32_t *>(s.plane0.contents());
  auto meta = static_cast<const uint32_t *>(s.meta.contents());
  if (s.formatId != GGUF_FMT_AF4G64 || !codes || !meta || s.inputSize % 64 ||
      (uint64_t(expert) + 1) * outputs > s.outputSize)
    throw std::runtime_error("requires CPU-visible resident affine Q4 group-64 expert projections");
  const uint64_t end = (uint64_t(expert) + 1) * outputs * s.inputSize;
  if (end / 2 > s.plane0.sizeBytes() || end / 64 * sizeof(uint32_t) > s.meta.sizeBytes())
    throw std::runtime_error("expert exceeds resident projection planes");
  std::vector<_Float16> result(size_t(outputs) * s.inputSize);
  for (uint32_t out = 0; out < outputs; ++out) {
    const uint32_t row = expert * outputs + out;
    for (uint32_t k = 0; k < s.inputSize; ++k) {
      const uint32_t m = meta[quant_tile_index(row, k / 64, s.inputSize / 64)];
      const uint32_t slot = quant_slot(k % 32);
      const uint32_t word = codes[4 * quant_tile_index(row, k / 32, s.inputSize / 32) + slot / 8];
      const uint32_t q = (word >> ((slot % 8) / 2 * 4 + (slot & 1) * 16)) & 15;
      result[size_t(out) * s.inputSize + k] = _Float16(gain * std::fma(fromBf16(m), float(q), fromBf16(m >> 16)));
    }
  }
  return result;
}

struct ExpertGroup;
struct Job {
  ExpertGroup *group;
  HotExpertSpec spec;
  std::vector<uint32_t> rows;
  std::vector<uint16_t> output;
  bool succeeded = false;
};

// One channel group per expert and one token per spatial element. The
// grouped convolutions have independent weights and do not mix expert rows.
class ExpertProgram {
public:
  ExpertProgram(metal::MetalBackend &backend, const BlockMoeWeights &w, MoeShape s, std::span<const HotExpertSpec> specs)
      : rows_(specs.front().rows), hidden_(s.hiddenSize), channels_(hidden_ * specs.size()),
        input_(ane::Surface::create(backend, channels_, rows_, ane::Surface::Element::Float16)),
        output_(ane::Surface::create(backend, channels_, rows_, ane::Surface::Element::Float16)),
        event_(backend.newSharedEvent()) {
    const uint32_t groups = static_cast<uint32_t>(specs.size());
    const uint32_t mid = s.expertIntermediateSize;
    const float *scales = static_cast<const float *>(w.expertScales.contents());
    const auto slots = static_cast<const uint32_t *>(w.slotTable.contents());
    if (s.gateSoftcap || s.upSoftcap)
      throw std::runtime_error("requires unbounded SwiGLU");
    if (!scales || !slots || w.stream || w.slots != s.experts ||
        std::ranges::any_of(specs, [&](const auto &spec) { return slots[spec.expert] != spec.expert; }))
      throw std::runtime_error("requires resident experts in checkpoint order");
    std::vector<uint8_t> blob(64, 0);
    blob[0] = 3;
    blob[4] = 2;
    std::ostringstream mil;
    auto tensor = [](uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
      return "tensor<fp16, [" + std::to_string(a) + ", " + std::to_string(b) + ", " + std::to_string(c) + ", " +
             std::to_string(d) + "]>";
    };
    auto dims = [](uint32_t a, uint32_t b, uint32_t c) {
      return "tensor<int32, [4]>([1, " + std::to_string(a) + ", " + std::to_string(b) + ", " + std::to_string(c) + "])";
    };
    const auto h = tensor(1, channels_, 1, rows_), i = tensor(1, groups * mid, 1, rows_), flat = tensor(1, 1, channels_, rows_);
    mil << "program(1.3)\n{\nfunc expert<ios18>(" << input_.bufferType(channels_, rows_) << " x) {\n"
        << flat << " xt = tensor_buffer_to_tensor<ios17>(input = x);\n"
        << h << " x4 = reshape(x = xt, shape = " << dims(channels_, 1, rows_) << ");\n";
    auto conv = [&](std::string name, std::string src, const QuantizedSegment &seg, uint32_t out, unsigned projection) {
      const size_t offset = (blob.size() + 63) & ~size_t(63);
      blob.resize(offset);
      std::vector<_Float16> weights;
      weights.reserve(size_t(groups) * out * seg.inputSize);
      for (const auto &spec : specs) {
        const auto expert = unpack(seg, spec.expert, out, scales[projection * s.experts + spec.expert]);
        weights.insert(weights.end(), expert.begin(), expert.end());
      }
      const auto record = ane::constantBlob(weights);
      const size_t start = blob.size();
      blob.insert(blob.end(), record.begin() + ane::kConstantOffset, record.end());
      const uint64_t data = start + 64;
      std::memcpy(blob.data() + start + 16, &data, sizeof(data));
      const auto wt = tensor(groups * out, seg.inputSize, 1, 1);
      mil << wt << " w" << name << " = const()[name = string(\"w" << name << "\"), val = " << wt
          << "(BLOBFILE(path = string(\"@model_path/weights.bin\"), offset = uint64(" << start << ")))];\n"
          << tensor(1, groups * out, 1, rows_) << " " << name << " = conv(dilations = tensor<int32, [2]>([1,1]), "
          << "groups = int32(" << groups << "), pad = tensor<int32, [4]>([0,0,0,0]), pad_type = string(\"valid\"), "
          << "strides = tensor<int32, [2]>([1,1]), weight = w" << name << ", x = " << src << ");\n";
    };
    conv("g", "x4", w.gate.routed, mid, 0);
    conv("u", "x4", w.up.routed, mid, 1);
    mil << i << " sig = sigmoid(x = g);\n"
        << i << " silu = mul(x = g, y = sig);\n"
        << i << " gu = mul(x = silu, y = u);\n";
    conv("d", "gu", w.down.routed, hidden_, 2);
    mil << flat << " y = reshape(x = d, shape = " << dims(1, channels_, rows_) << ");\n"
        << output_.bufferType(channels_, rows_) << " out = tensor_to_tensor_buffer<ios17>(input = y, "
        << "interleave_factors = tensor<uint8, [4]>([1,1,1,1]), strides = tensor<int64, [4]>("
        << output_.strides(channels_) << "));\n} -> (out);\n}\n";
    program_ = std::make_unique<ane::Program>(mil.str(), blob,
                                              ane::Program::Limits{std::chrono::seconds(60), [] { return false; }});
    binding_.emplace(program_->bind(program_->procedure("expert"), std::span(&input_, 1), output_));
  }

  bool evaluate(std::span<Job> jobs, const uint16_t *input) {
    auto x = static_cast<_Float16 *>(input_.buffer.contents());
    const size_t stride = input_.strideBytes / sizeof(*x);
    for (size_t g = 0; g < jobs.size(); ++g) {
      const auto &rows = jobs[g].rows;
      for (uint32_t col = 0; col < hidden_; ++col) {
        auto dst = x + (g * hidden_ + col) * stride;
        for (size_t r = 0; r < rows.size(); ++r)
          dst[r] = _Float16(fromBf16(input[size_t(rows[r]) * hidden_ + col]));
        std::fill(dst + rows.size(), dst + rows_, _Float16(0));
      }
    }
    auto done = std::make_shared<std::promise<bool>>();
    auto future = done->get_future();
    const auto wait = ++serial_, signal = ++serial_;
    event_.signal(wait);
    program_->enqueue(*binding_, event_, wait, signal, [done](bool ok) { done->set_value(ok); });
    if (future.wait_for(std::chrono::seconds(5)) != std::future_status::ready || !future.get())
      return false;
    auto y = static_cast<const _Float16 *>(output_.buffer.contents());
    for (size_t g = 0; g < jobs.size(); ++g) {
      auto &job = jobs[g];
      job.output.resize(job.rows.size() * hidden_);
      for (size_t r = 0; r < job.rows.size(); ++r)
        for (uint32_t col = 0; col < hidden_; ++col) {
          const float value = y[(g * hidden_ + col) * (output_.strideBytes / 2) + r];
          if (!std::isfinite(value))
            return false;
          job.output[r * hidden_ + col] = toBf16(value);
        }
    }
    return true;
  }

private:
  uint32_t rows_, hidden_, channels_;
  ane::Surface input_, output_;
  metal::SharedEvent event_;
  uint64_t serial_ = 0;
  std::unique_ptr<ane::Program> program_;
  std::optional<ane::Program::Binding> binding_;
};

struct ExpertGroup {
  std::vector<HotExpertSpec> specs;
  std::unique_ptr<ExpertProgram> program;
  bool stopped = false;
  uint64_t completed = 0, evaluations = 0;
};
struct Batch {
  std::vector<Job> jobs;
};
} // namespace
struct HotExperts::Impl {
  metal::MetalBackend &backend;
  std::map<uint32_t, std::vector<ExpertGroup>> layers;
  bool trace;
};

void HotExperts::configure(std::string profile) {
  (void)parse(profile);
  selection = std::move(profile);
}
const std::string &HotExperts::profile() { return selection; }
HotExperts::HotExperts(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
HotExperts::~HotExperts() = default;

std::unique_ptr<HotExperts> HotExperts::create(metal::MetalBackend &backend, uint32_t layers, uint32_t experts) {
  if (selection.empty())
    return {};
  auto state = std::make_unique<Impl>(Impl{backend, {}, selection == "trace"});
  const size_t width = selection.starts_with(groupedPrefix) ? 3 : 1;
  for (auto spec : parse(selection)) {
    if (spec.layer >= layers || spec.expert >= experts)
      throw std::invalid_argument("hot expert outside target dimensions");
    auto &groups = state->layers[spec.layer];
    auto group = std::ranges::find_if(groups, [&](const ExpertGroup &g) {
      return g.specs.size() < width && g.specs.front().rows == spec.rows;
    });
    if (group == groups.end())
      groups.emplace_back().specs.push_back(spec);
    else
      group->specs.push_back(spec);
  }
  return std::unique_ptr<HotExperts>(new HotExperts(std::move(state)));
}
uint64_t HotExperts::completedRows() const {
  uint64_t total = 0;
  for (const auto &[layer, residents] : impl_->layers)
    for (const auto &expert : residents)
      total += expert.completed;
  return total;
}
uint64_t HotExperts::completedEvaluations() const {
  uint64_t total = 0;
  for (const auto &[layer, groups] : impl_->layers)
    for (const auto &group : groups)
      total += group.evaluations;
  return total;
}
bool HotExperts::takes(uint32_t layer) const { return impl_->trace || impl_->layers.contains(layer); }

void HotExperts::add(metal::CommandGraph &graph, uint32_t layer, const MoeBuffers &buffers,
                     const BlockMoeWeights &weights, const MoePlan &plan, const std::function<void(uint32_t)> &passes) {
  const auto scratch = buffers.scratch;
  const auto shape = plan.shape();
  const uint32_t maxTiles = plan.maximumTiles();
  if (impl_->trace) {
    graph.host([=] {
      auto tiles = static_cast<const MoeTileDescriptor *>(scratch.tileDescriptors.contents());
      auto count = static_cast<const MoeTileCount *>(scratch.tileCount.contents());
      std::vector<uint32_t> counts(shape.experts);
      for (uint32_t t = 0; t < count->tiles; ++t)
        if (tiles[t].expert < shape.experts)
          counts[tiles[t].expert] += tiles[t].rows;
      std::ostringstream out;
      out << "moe-route-counts " << layer;
      for (auto n : counts)
        out << ' ' << n;
      std::fprintf(stderr, "%s\n", out.str().c_str());
    });
    passes(MOE_TILES_ALL);
    return;
  }
  auto batch = std::make_shared<Batch>();
  for (auto &group : impl_->layers.at(layer)) {
    if (plan.rows() < group.specs.front().rows / 2 || group.stopped)
      continue;
    if (!group.program) {
      try {
        group.program = std::make_unique<ExpertProgram>(impl_->backend, weights, shape, group.specs);
      } catch (const std::exception &error) {
        group.stopped = true;
        std::fprintf(stderr, "moe-ane layer %u group starting at expert %u: %s; using GPU\n", layer,
                     group.specs.front().expert, error.what());
        continue;
      }
    }
    for (const auto &spec : group.specs)
      batch->jobs.push_back(Job{&group, spec, {}, {}, false});
  }
  if (batch->jobs.empty()) {
    passes(MOE_TILES_ALL);
    return;
  }
  // Phase 1: classify after routing and gather. The GPU row map remains
  // exactly as the router wrote it. Capacity overflow stays in the cold pass.
  graph.host([batch, scratch, maxTiles] {
    auto tiles = static_cast<MoeTileDescriptor *>(scratch.tileDescriptors.contents());
    auto count = static_cast<MoeTileCount *>(scratch.tileCount.contents());
    if (count->tiles > maxTiles)
      throw std::runtime_error("invalid MoE tile count");
    std::vector<MoeTileDescriptor> cold, hot;
    for (auto &job : batch->jobs) {
      job.rows.clear();
      job.succeeded = false;
      size_t available = 0;
      for (const auto &t : std::span(tiles, count->tiles))
        if (t.expert == job.spec.expert)
          available += t.rows;
      if (job.group->stopped || available < job.spec.rows / 2)
        continue;
      for (const auto &t : std::span(tiles, count->tiles)) {
        if (t.expert != job.spec.expert || job.rows.size() + t.rows > job.spec.rows)
          continue;
        for (uint32_t r = 0; r < t.rows; ++r)
          job.rows.push_back(t.first_row + r);
      }
      if (job.rows.size() < job.spec.rows / 2)
        job.rows.clear();
    }
    for (const auto &t : std::span(tiles, count->tiles)) {
      const bool picked = std::ranges::any_of(batch->jobs, [&](const Job &j) {
        return j.spec.expert == t.expert && std::ranges::find(j.rows, t.first_row) != j.rows.end();
      });
      (picked ? hot : cold).push_back(t);
    }
    std::copy(hot.begin(), hot.end(), std::copy(cold.begin(), cold.end(), tiles));
    count->resident = static_cast<uint32_t>(cold.size());
    for (unsigned i = 0; i < 3; ++i) {
      count->resident_gate_up_grid[i] = count->gate_up_grid[i];
      count->resident_down_grid[i] = count->down_grid[i];
      count->loaded_gate_up_grid[i] = count->gate_up_grid[i];
      count->loaded_down_grid[i] = count->down_grid[i];
    }
    count->resident_gate_up_grid[1] = count->resident_down_grid[1] = count->resident;
  });
  // Write to host-owned rows while Metal reads the same gathered input and
  // computes disjoint experts. Publish only after both branches have joined.
  graph.host(
      [batch, scratch, layer] {
        auto input = static_cast<const uint16_t *>(scratch.groupedInput.contents());
        auto remaining = std::span(batch->jobs);
        while (!remaining.empty()) {
          auto &group = *remaining.front().group;
          auto jobs = remaining.first(group.specs.size());
          remaining = remaining.subspan(jobs.size());
          if (std::ranges::all_of(jobs, [](const Job &job) { return job.rows.empty(); }))
            continue;
          bool success = false;
          try {
            success = group.program->evaluate(jobs, input);
          } catch (const std::exception &e) {
            std::fprintf(stderr, "moe-ane evaluation: %s\n", e.what());
          }
          if (success)
            ++group.evaluations;
          else
            group.stopped = true;
          for (auto &job : jobs)
            job.succeeded = success;
          if (jobs.size() > 1)
            std::fprintf(stderr, "moe-ane evaluation layer %u group %zu success %d\n", layer, jobs.size(), success);
        }
      },
      {}, metal::HostStepGpu::Idle, {}, [&] { passes(MOE_TILES_RESIDENT); });
  graph.host([batch, scratch, shape, layer] {
    auto tiles = static_cast<MoeTileDescriptor *>(scratch.tileDescriptors.contents());
    auto count = static_cast<MoeTileCount *>(scratch.tileCount.contents());
    auto output = static_cast<uint16_t *>(scratch.expertOutput.contents());
    uint32_t failed = count->resident;
    for (uint32_t t = count->resident; t < count->tiles; ++t) {
      auto job =
          std::ranges::find_if(batch->jobs, [&](const Job &j) { return j.spec.expert == tiles[t].expert; });
      if (job == batch->jobs.end() || !job->succeeded)
        tiles[failed++] = tiles[t];
    }
    count->tiles = failed;
    count->loaded_gate_up_grid[1] = count->loaded_down_grid[1] = failed - count->resident;
    for (const auto &job : batch->jobs) {
      if (job.rows.empty())
        continue;
      if (job.succeeded) {
        job.group->completed += job.rows.size();
        for (size_t r = 0; r < job.rows.size(); ++r)
          std::copy_n(job.output.data() + r * shape.hiddenSize, shape.hiddenSize,
                      output + size_t(job.rows[r]) * shape.hiddenSize);
      }
      std::fprintf(stderr, "moe-ane layer %u expert %u rows %zu capacity %u device %s\n", layer,
                   job.spec.expert, job.rows.size(), job.spec.rows,
                   job.succeeded ? "ANE" : "GPU-fallback");
    }
  });
  passes(MOE_TILES_LOADED);
}
} // namespace splash::ops
