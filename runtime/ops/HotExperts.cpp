#include "ops/HotExperts.hpp"
#include "AwakeClock.hpp"
#include "StderrLine.hpp"
#include "ane/Program.hpp"
#include "metal/abi/QuantFormat.h"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <iomanip>
#include <map>
#include <mutex>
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

// The timing probes (SPLASH_MOE_ANE_TIMING=1): the parts of a prefill
// command's hot layers, summed in fixed storage from the command's first
// host step to HotExperts::report. A call's parts count once per ANE
// evaluation, every other part once per hot layer of the command (a step).
// A hot layer runs GPU buffer A (routing), buffer G (the gather) beside the
// classify step, buffer C (the cold passes) beside the evaluate step, the
// merge step, and buffer E (the replay pass, the combine and the layers' work
// up to the next hot layer's classify step). The classify step and G end at
// the later of the step's return and G's GPU end, from which the parts after
// the two count (classify_resume, evaluate_signal, evaluate_pickup). Both
// steps beside C end at the later of the two, the join.
enum Part : size_t {
  // G's GPU start less A's GPU end, and G from its GPU start to its end.
  GatherStart,
  GatherGpu,
  // From A's GPU end to the runner taking the classify step up, and its
  // work: both beside G, so neither is time the GPU idles.
  ClassifyPickup,
  ClassifyWork,
  // The classify step's return less G's GPU end: positive where the step
  // ended last and the GPU idled for as long (ClassifyLate), else G ended
  // last and the buffers after the step waited behind it (GatherLate, its
  // magnitude).
  ClassifyMargin,
  ClassifyLate,
  GatherLate,
  // From the later of the classify step's return and G's GPU end, not from
  // the return alone, to C's GPU start; and the time the GPU idles around the
  // step: ahead of G, a late step's wait and that restart.
  ClassifyResume,
  ClassifyGap,
  // Both from the later of the classify step's return and G's GPU end: the
  // GPU end of the buffer that signals the evaluate step, which holds nothing
  // else and is committed ahead of C, and the runner taking the evaluate step
  // up. Neither is negative: the step reads the gathered rows on the CPU, and
  // a step after beside dispatches runs only once their buffer has ended
  // (metal::EventStep); the prefill benchmark fails a timed row whose least
  // pickup is (dev/benchmarks/moe_ane_prefill.py). Then the step's work: the
  // evaluations of the layer's groups.
  EvaluateSignal,
  EvaluatePickup,
  EvaluateWork,
  // C's GPU start less the GPU end of that buffer, and C from its GPU start
  // to its end.
  ColdAfterSignal,
  ColdGpu,
  // The evaluate step's return less C's GPU end: positive where the ANE side
  // ended last and stretched the layer by as much (AneLate), else the GPU
  // side ended last and the ANE's result waited (GpuLate, its magnitude).
  Margin,
  AneLate,
  GpuLate,
  // Less C's GPU end: the GPU end of the buffer that signals the merge step,
  // which holds nothing else and is committed once the evaluate step
  // returned, and the runner taking the merge step up. Negative where the
  // merge step did not wait for C.
  MergeSignalAfterCold,
  MergePickupAfterCold,
  // The runner taking the merge step up, from the evaluate step's return
  // and from the join.
  MergePickupAfterEvaluate,
  MergePickup,
  // The merge step's work, of it the copies of the evaluations' rows into
  // the expert output and the lines it writes to stderr, from its return to
  // E's GPU start, and from C's GPU end to E's GPU start: the time the GPU
  // idles around the step, which counts a positive margin.
  MergeWork,
  MergeCopy,
  MergePrint,
  MergeResume,
  MergeGap,
  // An evaluation (ExpertProgram::evaluate): the conversion of its rows into
  // the input surface, the call that queues it, from before that call to the
  // ANE's completion report (the call's time counts in it), from the report
  // to the runner going on, and the conversion of its output rows.
  CallConvertIn,
  CallSubmit,
  CallEngine,
  CallWake,
  CallConvertOut,
  // The same parts summed over the evaluations of one layer.
  StepConvertIn,
  StepSubmit,
  StepEngine,
  StepWake,
  StepConvertOut,
  Parts
};
constexpr std::array<const char *, Parts> partNames = {
    "gather_start", "gather_gpu", "classify_pickup", "classify_work", "classify_margin", "classify_late",
    "gather_late", "classify_resume", "classify_gap", "evaluate_signal", "evaluate_pickup", "evaluate_work",
    "cold_after_signal", "cold_gpu", "margin", "ane_late", "gpu_late", "merge_signal_after_cold",
    "merge_pickup_after_cold", "merge_pickup_after_evaluate", "merge_pickup", "merge_work", "merge_copy",
    "merge_print", "merge_resume", "merge_gap", "call_convert_in", "call_submit", "call_engine", "call_wake",
    "call_convert_out", "step_convert_in", "step_submit", "step_engine", "step_wake", "step_convert_out"};
// The upper bounds of the buckets a part's times fall in by their magnitude,
// but the last bucket's, in microseconds.
constexpr std::array<double, 9> bucketBounds = {50, 100, 200, 400, 800, 1600, 3200, 6400, 12800};
// An evaluation's parts in seconds, in the order of Part's from CallConvertIn.
using EvaluationTimes = std::array<double, 5>;
struct TimingProbe {
  // A part's times since the last report: how many, their sum, the least and
  // the most with the number of times before it, and the same count and sum
  // per bucket.
  struct Span {
    uint32_t count = 0, mostAt = 0;
    double sum = 0, least = 0, most = 0;
    std::array<uint32_t, bucketBounds.size() + 1> counts{};
    std::array<double, bucketBounds.size() + 1> sums{};
  };
  bool on = false;
  std::mutex mutex;
  std::array<Span, Parts> parts{};

  // Under mutex, as every change of the sums is: the runner, Metal's
  // completion thread and the thread that reports take turns.
  void add(size_t part, double seconds) {
    Span &span = parts[part];
    if (!span.count || seconds < span.least)
      span.least = seconds;
    if (!span.count || seconds > span.most) {
      span.most = seconds;
      span.mostAt = span.count;
    }
    const size_t bucket = std::ranges::upper_bound(bucketBounds, std::abs(seconds) * 1e6) - bucketBounds.begin();
    ++span.counts[bucket];
    span.sums[bucket] += seconds;
    span.sum += seconds;
    ++span.count;
  }
  void add(Part first, const EvaluationTimes &times) {
    for (size_t part = 0; part < times.size(); ++part)
      add(first + part, times[part]);
  }
  // A hot layer's three round trips, once its command completed.
  void step(const metal::HostStepTiming &classify, const metal::HostStepTiming &evaluate,
            const metal::HostStepTiming &merge) {
    const double gatherStart = classify.besideStart, gatherEnd = classify.besideEnd;
    const double coldStart = evaluate.besideStart, coldEnd = evaluate.besideEnd;
    const double classifyMargin = classify.done - gatherEnd, joined = std::max(classify.done, gatherEnd);
    const double margin = evaluate.done - coldEnd;
    const std::lock_guard hold(mutex);
    add(GatherStart, gatherStart - classify.beforeEnd);
    add(GatherGpu, gatherEnd - gatherStart);
    add(ClassifyPickup, classify.pickup - classify.beforeEnd);
    add(ClassifyWork, classify.done - classify.pickup);
    add(ClassifyMargin, classifyMargin);
    add(classifyMargin > 0 ? ClassifyLate : GatherLate, std::abs(classifyMargin));
    add(ClassifyResume, coldStart - joined);
    add(ClassifyGap, gatherStart - classify.beforeEnd + coldStart - gatherEnd);
    add(EvaluateSignal, evaluate.beforeEnd - joined);
    add(EvaluatePickup, evaluate.pickup - joined);
    add(EvaluateWork, evaluate.done - evaluate.pickup);
    add(ColdAfterSignal, coldStart - evaluate.beforeEnd);
    add(ColdGpu, coldEnd - coldStart);
    add(Margin, margin);
    add(margin > 0 ? AneLate : GpuLate, std::abs(margin));
    add(MergeSignalAfterCold, merge.beforeEnd - coldEnd);
    add(MergePickupAfterCold, merge.pickup - coldEnd);
    add(MergePickupAfterEvaluate, merge.pickup - evaluate.done);
    add(MergePickup, merge.pickup - std::max(evaluate.done, coldEnd));
    add(MergeWork, merge.done - merge.pickup);
    add(MergeResume, merge.afterStart - merge.done);
    add(MergeGap, merge.afterStart - coldEnd);
  }
} probe;
// The awake clock's seconds, which a command buffer's GPU times count too,
// while the probes are on.
double stamp() {
  return probe.on ? std::chrono::duration<double>(AwakeClock::now().time_since_epoch()).count() : 0.0;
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

  bool evaluate(std::span<Job> jobs, const uint16_t *input, EvaluationTimes &times) {
    const double begun = stamp();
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
    struct Report {
      std::promise<bool> result;
      double at = 0;
    };
    auto done = std::make_shared<Report>();
    auto future = done->result.get_future();
    const auto wait = ++serial_, signal = ++serial_;
    const double filled = stamp();
    event_.signal(wait);
    program_->enqueue(*binding_, event_, wait, signal, [done](bool ok) {
      done->at = stamp();
      done->result.set_value(ok);
    });
    const double queued = stamp();
    if (future.wait_for(std::chrono::seconds(5)) != std::future_status::ready || !future.get())
      return false;
    const double woken = stamp();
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
    times = {filled - begun, queued - filled, done->at - filled, woken - done->at, stamp() - woken};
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
  const char *timing = std::getenv("SPLASH_MOE_ANE_TIMING");
  if (!probe.on && timing && std::string_view(timing) == "1") {
    probe.on = true;
    writeStderrLine("moe-ane-timing on");
  }
}
const std::string &HotExperts::profile() { return selection; }
// One line of JSON: the command's wall and GPU times and the sum of its
// buffers' GPU times, and each part as its count, sum, least, most, the
// number of times before the most, and its buckets' counts and sums
// (bucketBounds); all times in microseconds. A command without a hot layer
// writes its own times alone. The sums then start again.
void HotExperts::report(const metal::CommandTiming &command) {
  if (!probe.on)
    return;
  std::ostringstream line;
  line << std::fixed << std::setprecision(1) << "moe-ane-timing {\"wall_us\":" << command.wallSeconds * 1e6
       << ",\"gpu_us\":" << command.gpuSeconds * 1e6 << ",\"buffers_us\":" << command.bufferSeconds * 1e6;
  {
    const std::lock_guard hold(probe.mutex);
    for (size_t part = 0; part < Parts; ++part) {
      const TimingProbe::Span &span = probe.parts[part];
      if (!span.count)
        continue;
      const auto list = [&](const auto &values, auto scale) {
        for (size_t bucket = 0; bucket < values.size(); ++bucket)
          line << (bucket ? ',' : '[') << values[bucket] * scale;
        line << ']';
      };
      line << ",\"" << partNames[part] << "\":[" << span.count << ',' << span.sum * 1e6 << ',' << span.least * 1e6
           << ',' << span.most * 1e6 << ',' << span.mostAt << ',';
      list(span.counts, 1u);
      line << ',';
      list(span.sums, 1e6);
      line << ']';
    }
    probe.parts = {};
  }
  line << '}';
  writeStderrLine(line.str());
}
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
                     const BlockMoeWeights &weights, const MoePlan &plan, const std::function<void(bool)> &gather,
                     const std::function<void(uint32_t)> &passes) {
  const auto scratch = buffers.scratch;
  const auto shape = plan.shape();
  const uint32_t maxTiles = plan.maximumTiles();
  if (impl_->trace) {
    gather(false);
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
    gather(false);
    passes(MOE_TILES_ALL);
    return;
  }
  // The timing probes' round trips of the layer's three steps, which the
  // command's completion hands on in their order.
  std::function<void(const metal::HostStepTiming &)> classified, evaluated, merged;
  if (probe.on) {
    auto trips = std::make_shared<std::array<metal::HostStepTiming, 2>>();
    classified = [trips](const metal::HostStepTiming &trip) { (*trips)[0] = trip; };
    evaluated = [trips](const metal::HostStepTiming &trip) { (*trips)[1] = trip; };
    merged = [trips](const metal::HostStepTiming &trip) { probe.step((*trips)[0], (*trips)[1], trip); };
  }
  // Phase 1: classify after routing, beside the gather, so that the GPU works
  // through the step and the buffers after it mostly queue behind that work.
  // Pooled over 11 timed sessions on an M1 Max (a 3763-token prompt's two
  // chunks, whose gather takes 0.19 ms), the GPU's idle around the step fell
  // from about 0.94 ms a layer-step, where the GPU waited for the step, to
  // about 0.57 ms: a third to a half of the fall is steady, by where a stall
  // is taken to begin (0.8 to 3.2 ms), and the rest is fewer such stalls,
  // whose share differs widely from one session to the next. The step
  // reorders the tiles and writes their count's grids, none of which the
  // gather by the grouped routes uses. The GPU row map remains exactly as the
  // router wrote it. Capacity overflow stays in the cold pass.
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
  }, classified, metal::HostStepGpu::Idle, {}, [&] { gather(true); }, {scratch.tileDescriptors, scratch.tileCount});
  // Write to host-owned rows while Metal reads the same gathered input and
  // computes disjoint experts. Publish only after both branches have joined.
  graph.host(
      [batch, scratch, layer] {
        auto input = static_cast<const uint16_t *>(scratch.groupedInput.contents());
        auto remaining = std::span(batch->jobs);
        EvaluationTimes layerTimes{};
        while (!remaining.empty()) {
          auto &group = *remaining.front().group;
          auto jobs = remaining.first(group.specs.size());
          remaining = remaining.subspan(jobs.size());
          if (std::ranges::all_of(jobs, [](const Job &job) { return job.rows.empty(); }))
            continue;
          bool success = false;
          EvaluationTimes times{};
          try {
            success = group.program->evaluate(jobs, input, times);
          } catch (const std::exception &e) {
            std::fprintf(stderr, "moe-ane evaluation: %s\n", e.what());
          }
          if (probe.on && success) {
            const std::lock_guard hold(probe.mutex);
            probe.add(CallConvertIn, times);
            for (size_t part = 0; part < times.size(); ++part)
              layerTimes[part] += times[part];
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
        if (probe.on) {
          const std::lock_guard hold(probe.mutex);
          probe.add(StepConvertIn, layerTimes);
        }
      },
      evaluated, metal::HostStepGpu::Idle, {}, [&] { passes(MOE_TILES_RESIDENT); });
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
    double copying = 0, printing = 0;
    for (const auto &job : batch->jobs) {
      if (job.rows.empty())
        continue;
      const double begun = stamp();
      if (job.succeeded) {
        job.group->completed += job.rows.size();
        for (size_t r = 0; r < job.rows.size(); ++r)
          std::copy_n(job.output.data() + r * shape.hiddenSize, shape.hiddenSize,
                      output + size_t(job.rows[r]) * shape.hiddenSize);
      }
      const double copied = stamp();
      std::fprintf(stderr, "moe-ane layer %u expert %u rows %zu capacity %u device %s\n", layer,
                   job.spec.expert, job.rows.size(), job.spec.rows,
                   job.succeeded ? "ANE" : "GPU-fallback");
      copying += copied - begun;
      printing += stamp() - copied;
    }
    if (probe.on) {
      const std::lock_guard hold(probe.mutex);
      probe.add(MergeCopy, copying);
      probe.add(MergePrint, printing);
    }
  }, merged);
  passes(MOE_TILES_LOADED);
}
} // namespace splash::ops
