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
// classify step, buffer C (the cold passes) beside the evaluate step, and
// buffer E (the merge of the rows that step published, the replay passes, the
// combine and the layers' work up to the next hot layer's classify step),
// which is committed as the evaluate step returns. The classify step and G
// end at the later of the step's return and G's GPU end, from which the parts
// after the two count (classify_resume, evaluate_signal, evaluate_pickup).
// The evaluate step and C end at the later of the two, the join.
enum Part : size_t {
  // From the runner beginning to wait for the classify step, as the evaluate
  // step of the hot layer before it returned or, for a command's first, as
  // the step was queued, to A's GPU end: the wait the runner spins through
  // (kClassifyPickupSpin).
  ClassifyWait,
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
  // From the join to E's GPU start, and from C's GPU end to E's GPU start:
  // the time the GPU idles between the cold passes and the merge, which
  // counts a positive margin.
  EvaluateResume,
  MergeGap,
  // With SPLASH_MOE_ANE_TIMING=2 alone, which gives the merge a buffer of its
  // own, one more per hot layer than the layer otherwise takes: that buffer
  // from its GPU start to its end.
  MergeGpu,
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
    "classify_wait", "gather_start", "gather_gpu", "classify_pickup", "classify_work", "classify_margin",
    "classify_late", "gather_late", "classify_resume", "classify_gap", "evaluate_signal", "evaluate_pickup",
    "evaluate_work", "cold_after_signal", "cold_gpu", "margin", "ane_late", "gpu_late", "evaluate_resume",
    "merge_gap", "merge_gpu", "call_convert_in", "call_submit", "call_engine", "call_wake", "call_convert_out",
    "step_convert_in", "step_submit", "step_engine", "step_wake", "step_convert_out"};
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
  // Whether the probes are on, and whether the merge has a buffer of its own.
  bool on = false, split = false;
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
  // A hot layer's two round trips, once its command completed.
  void step(const metal::HostStepTiming &classify, const metal::HostStepTiming &evaluate) {
    const double gatherStart = classify.besideStart, gatherEnd = classify.besideEnd;
    const double coldStart = evaluate.besideStart, coldEnd = evaluate.besideEnd;
    const double classifyMargin = classify.done - gatherEnd, joined = std::max(classify.done, gatherEnd);
    const double margin = evaluate.done - coldEnd;
    const std::lock_guard hold(mutex);
    add(ClassifyWait, classify.beforeEnd - classify.awaited);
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
    add(EvaluateResume, evaluate.afterStart - std::max(evaluate.done, coldEnd));
    add(MergeGap, evaluate.afterStart - coldEnd);
    if (split)
      add(MergeGpu, evaluate.afterEnd - evaluate.afterStart);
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

// How long the runner spins for a hot layer's classify step
// (metal::EventStep::pickupSpin). It waits for that step from the return of
// the evaluate step of the hot layer before it, through the rest of that
// layer's buffer C, its buffer E and this layer's buffer A (TimingProbe): on
// an M1 Max, for a 3763-token prompt's two chunks, 34 to 59 ms (312 waits:
// the median 42.5 ms, the longest 59.3 ms), and 26 to 39 ms for a command's
// first hot layer, from the step's queueing; in the timed sessions after
// that one the waits ran to 71.2 ms, the longest seen. A runner that slept on
// the step's event that long took the step up late in about 24 of a prompt's
// 80 layer-steps and worked slowly for a while after, its conversions for the
// ANE about 1.6 times as long, and the GPU idled through both: about 1.15 ms
// a layer-step around the classify step, against about 0.15 ms where the
// runner spun, at the price of a core busy through a prefill command with
// hot layers. The bound is 1.4 times the longest wait seen, which leaves
// room for a GPU slowed by as much and for a longer history. A wait longer
// than the bound costs the whole spin, a tenth of a second of a core, and
// the step is still taken up late: past the bound the runner sleeps as it
// does for any step, and a layer that long loses to the late step about a
// millisecond of its own much longer time.
constexpr auto kClassifyPickupSpin = std::chrono::milliseconds(100);

struct ExpertGroup;
// An expert of a hot layer's step: the first of the layer's staged rows that
// is its own (Stage), of its capacity; the grouped rows the classify step
// picked for it; and whether the evaluate step published them.
struct Job {
  ExpertGroup *group;
  HotExpertSpec spec;
  uint32_t staged;
  std::vector<uint32_t> rows;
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

  // Evaluates the jobs' rows of `input`, the grouped rows, into their staged
  // rows of `staged`. False where it failed or an output is not finite: the
  // staged rows then hold whatever it wrote so far.
  bool evaluate(std::span<const Job> jobs, const uint16_t *input, uint16_t *staged, EvaluationTimes &times) {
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
      const auto &job = jobs[g];
      uint16_t *output = staged + size_t(job.staged) * hidden_;
      for (size_t r = 0; r < job.rows.size(); ++r)
        for (uint32_t col = 0; col < hidden_; ++col) {
          const float value = y[(g * hidden_ + col) * (output_.strideBytes / 2) + r];
          if (!std::isfinite(value))
            return false;
          output[r * hidden_ + col] = toBf16(value);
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
// What the host steps of a scratch's hot layers hand the buffer after the
// cold passes, in Shared tensors of their own, which no pass beside a step
// binds: the rows the evaluate step staged, a job's from its first on; each
// staged row's grouped row, ~0u for none; the hot tiles to replay; and the
// control (MoeHotControl). A scratch's layers share them as they share the
// scratch: one's buffer after the cold passes ended by the next one's
// classify step. A layer whose classify step does not run to its end finds
// the stage as the layer before it left it, which the control's serial tells
// its merge (HotExperts::add).
struct Stage {
  metal::MetalBuffer rows, routes, tiles, control;
};
} // namespace
struct HotExperts::Impl {
  metal::MetalBackend &backend;
  std::map<uint32_t, std::vector<ExpertGroup>> layers;
  bool trace;
  // The most staged rows of a layer, its experts' capacities, and the stages
  // by the contents of their scratch's tile count. That key is an address in
  // the prefill arena and assumes the arena lives as long as the runtime
  // (model::PrefillArena): no stage is ever erased, so an arena allocated
  // anew would leave the stages of its old addresses allocated until the
  // target is destroyed.
  uint32_t stagedRows;
  std::map<const void *, Stage> stages;
  // The serial of the hot layer's step added last (MoeHotControl): a step of
  // a graph draws the next, so no two steps of the target's graphs share
  // one, and none has 0, a stage's before a step wrote it. The stages are
  // the target's own, so its serials are all a stage ever holds.
  uint64_t serial = 0;
};

void HotExperts::configure(std::string profile) {
  (void)parse(profile);
  selection = std::move(profile);
  const char *timing = std::getenv("SPLASH_MOE_ANE_TIMING");
  const std::string_view mode = timing ? timing : "";
  if (!probe.on && (mode == "1" || mode == "2")) {
    probe.on = true;
    probe.split = mode == "2";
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
  auto state = std::make_unique<Impl>(Impl{backend, {}, selection == "trace", 0, {}});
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
  for (const auto &[layer, groups] : state->layers) {
    uint32_t rows = 0;
    for (const auto &group : groups)
      for (const auto &spec : group.specs)
        rows += spec.rows;
    state->stagedRows = std::max(state->stagedRows, rows);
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
                     const std::function<void(uint32_t, const MoeBuffers &)> &passes) {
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
    passes(MOE_TILES_ALL, buffers);
    return;
  }
  auto batch = std::make_shared<Batch>();
  // The layer's staged rows: its jobs' capacities, one after another.
  uint32_t stagedRows = 0;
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
    for (const auto &spec : group.specs) {
      batch->jobs.push_back(Job{&group, spec, stagedRows, {}, false});
      stagedRows += spec.rows;
    }
  }
  if (batch->jobs.empty()) {
    gather(false);
    passes(MOE_TILES_ALL, buffers);
    return;
  }
  Stage &made = impl_->stages[scratch.tileCount.contents()];
  if (!made.control) {
    const auto allocate = [&](uint64_t bytes, const char *label) {
      return impl_->backend.allocateBuffer(bytes, metal::BufferStorage::Shared, label);
    };
    const uint64_t rows = impl_->stagedRows;
    // A tile holds a row at least, so the staged rows bound the hot tiles.
    made = {allocate(rows * shape.hiddenSize * sizeof(uint16_t), "moe-hot-rows"),
            allocate(rows * sizeof(uint32_t), "moe-hot-routes"),
            allocate(rows * sizeof(MoeTileDescriptor), "moe-hot-tiles"),
            allocate(sizeof(MoeHotControl), "moe-hot-control")};
  }
  const Stage stage = made;
  // The merge's blocks, of a tile's rows as the gather's, and its grid.
  const uint32_t block = plan.tileRows(), blocks = (stagedRows + block - 1) / block;
  const metal::DispatchSize mergeGrid{blocks, shape.hiddenSize / 256, 1};
  // The timing probes' round trips of the layer's two steps, which the
  // command's completion hands on in their order.
  std::function<void(const metal::HostStepTiming &)> classified, evaluated;
  if (probe.on) {
    auto classify = std::make_shared<metal::HostStepTiming>();
    classified = [classify](const metal::HostStepTiming &trip) { *classify = trip; };
    evaluated = [classify](const metal::HostStepTiming &trip) { probe.step(*classify, trip); };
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
  // router wrote it. Capacity overflow stays in the cold pass. It leaves the
  // stage with nothing published and every hot tile to replay, which only an
  // evaluate step that ran to its end changes. The runner spins for the step
  // (kClassifyPickupSpin); the evaluate step follows the gather within the
  // runner's own spin and asks for none.
  //
  // A classify step that does not run to its end rewrites nothing of the
  // stage. That happens only in a command that is failing: the buffer before
  // the step failed, the step threw, an earlier step halted the command, or
  // the runner is stopping. The evaluate step is then skipped as well, and
  // the buffers beside the two steps and after them are committed all the
  // same (metal::EventStep). The cold passes compute every tile of the layer,
  // by the count as the grouping wrote it, and the buffer after them finds
  // the stage as the hot layer before this one on the scratch left it, in
  // this command or an earlier one: that layer's published rows and routes,
  // and its tiles left to replay. The control's serial tells the two apart.
  // The step draws one that no other step of the target's graphs has, its
  // classify step writes it with the rest of the control, and
  // moe_merge_rows, which heads that buffer on a grid of its own, compares
  // the control's with the one in its parameters: on another step's it moves
  // no row and zeroes the replay's count and its grids' y, so that the
  // replay passes dispatch nothing. The layer's expert output is then what
  // the cold passes wrote, every tile's: a whole GPU pass, as a layer of a
  // failing command was before the GPU merged. The same holds for each later
  // hot layer of that command, none of whose classify steps runs.
  //
  // That zeroing, with the mark beside it (below), is the GPU's only write
  // of the stage, and nothing but a failing command makes it. It is ordered
  // against the host steps as the merge's reads are. The merge's buffer is
  // committed once the layer's evaluate step returned or was skipped, its
  // classify step before it, on the runner's one thread
  // (metal::HostSteps::commitAfter): neither runs beside or after it. The
  // next step that writes the stage, the classify step of the next hot layer
  // on the scratch, runs at the signal that ends the buffer before it, this
  // one or one committed after it on the same queue, and in the failing
  // command not at all; a later command takes the backend only once this one
  // completed, and an unhealthy backend takes none. No dispatch beside a
  // step binds the stage, which the steps' write lists have the backend
  // check.
  //
  // And the merge never disarms a stage its own layer's classify step wrote:
  // that step's last write is the control with the serial, and nothing else
  // writes the serial. Were it ever to, the host would count nothing amiss.
  // The layer's hot tiles would be neither merged nor replayed, their
  // grouped rows left as the layer before wrote them, while the evaluate
  // step, which counts its rows before the GPU decides, had them published:
  // the calls, the rows and the fallbacks of a prefill that went well. So
  // the merge that disarms also marks the control (MoeHotControl::disarmed),
  // and the classify step that next writes the stage reads the mark first,
  // one load, and throws on it: its command fails, and the engine with it,
  // rather than go on from another layer's rows. A mark that step finds is
  // no failing command's. A failing command's disarm leaves the mark as
  // well, where no step reads it: once a classify step did not run to its
  // end no later step of its command runs, and the command's failure leaves
  // the backend unhealthy, which takes no other (under dispatch profiling a
  // command ends at the step that threw, ahead of its merge). So a classify
  // step that runs follows, in its command and in every one before it, only
  // merges whose own layer's classify step ran to its end, and a mark is one
  // of theirs. The run again of a prefill command whose Neural Engine FFN
  // failed (Runtime::prefillAsync) follows a command that succeeded. And a
  // stage begins without a mark: Metal fills a new buffer with zeros, and
  // the backend makes every buffer anew. One false disarm no step sees: that
  // of the last hot layer to run on a stage, which no classify step follows.
  //
  // A graph's serials are its own for one run. Submitted again, a graph
  // whose run fails before any classify step on a stage ran would find the
  // stage as its run before left it, under the serial of its last hot layer
  // on that stage: that layer alone would find its own serial, and take what
  // the run before staged for it as this run's; every hot layer before it
  // finds the last one's serial and disarms. No caller submits a graph
  // twice: a prefill command builds its graph anew, as does its run again. A
  // cache of prefill graphs would reopen this.
  const uint64_t serial = ++impl_->serial;
  graph.host([batch, scratch, stage, maxTiles, stagedRows, serial] {
    // The mark of a merge that took its own layer's stage for another
    // step's (above), which this step would write over.
    auto *const left = static_cast<MoeHotControl *>(stage.control.contents());
    if (left->disarmed)
      throw std::runtime_error("MoE hot stage disarmed by the merge of a layer whose classify step ran");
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
    if (hot.size() > stagedRows)
      throw std::runtime_error("invalid MoE hot tiles");
    std::copy(hot.begin(), hot.end(), std::copy(cold.begin(), cold.end(), tiles));
    count->resident = static_cast<uint32_t>(cold.size());
    for (unsigned i = 0; i < 3; ++i) {
      count->resident_gate_up_grid[i] = count->gate_up_grid[i];
      count->resident_down_grid[i] = count->down_grid[i];
    }
    count->resident_gate_up_grid[1] = count->resident_down_grid[1] = count->resident;
    auto routes = static_cast<uint32_t *>(stage.routes.contents());
    std::fill_n(routes, stagedRows, ~0u);
    for (const auto &job : batch->jobs)
      std::ranges::copy(job.rows, routes + job.staged);
    std::ranges::copy(hot, static_cast<MoeTileDescriptor *>(stage.tiles.contents()));
    MoeHotControl control{};
    control.replay.tiles = static_cast<uint32_t>(hot.size());
    for (unsigned i = 0; i < 3; ++i) {
      control.replay.gate_up_grid[i] = count->gate_up_grid[i];
      control.replay.down_grid[i] = count->down_grid[i];
    }
    control.replay.gate_up_grid[1] = control.replay.down_grid[1] = control.replay.tiles;
    control.serial = serial;
    *left = control;
  }, classified, metal::HostStepGpu::Idle, {}, [&] { gather(true); },
             {scratch.tileDescriptors, scratch.tileCount, stage.routes, stage.tiles, stage.control},
             kClassifyPickupSpin);
  // Phase 2: evaluate beside the cold passes, which read the same gathered
  // input, compute disjoint experts and bind nothing of the stage. The step
  // converts an evaluation's rows into its staged rows and, once every group
  // of the layer ran, publishes in the stage what succeeded: it takes those
  // experts' tiles from the replay, leaves the other staged rows no grouped
  // row, and tells the merge that rows are published. The buffer after the
  // step is committed as it returns, so where the cold passes end last the
  // merge queues behind them and the GPU waits for no host step. An evaluate
  // step that is skipped or does not reach that end, after a classify step
  // that ran to its own, leaves what the classify step wrote: nothing
  // published, and the GPU replays every hot tile. After a classify step that
  // did not, it is skipped, and the merge finds another step's serial
  // (above). The lines of what was published follow the step, when the GPU
  // need not wait for them.
  graph.host(
      [batch, scratch, stage] {
        auto input = static_cast<const uint16_t *>(scratch.groupedInput.contents());
        auto staged = static_cast<uint16_t *>(stage.rows.contents());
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
            success = group.program->evaluate(jobs, input, staged, times);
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
        }
        if (probe.on) {
          const std::lock_guard hold(probe.mutex);
          probe.add(StepConvertIn, layerTimes);
        }
        auto control = static_cast<MoeHotControl *>(stage.control.contents());
        auto tiles = static_cast<MoeTileDescriptor *>(stage.tiles.contents());
        auto routes = static_cast<uint32_t *>(stage.routes.contents());
        uint32_t replayed = 0;
        for (const auto &t : std::span(tiles, control->replay.tiles)) {
          auto job = std::ranges::find_if(batch->jobs, [&](const Job &j) { return j.spec.expert == t.expert; });
          if (job == batch->jobs.end() || !job->succeeded)
            tiles[replayed++] = t;
        }
        bool published = false;
        for (const auto &job : batch->jobs) {
          if (job.succeeded && !job.rows.empty()) {
            job.group->completed += job.rows.size();
            published = true;
          } else {
            std::fill_n(routes + job.staged, job.rows.size(), ~0u);
          }
        }
        control->replay.tiles = control->replay.gate_up_grid[1] = control->replay.down_grid[1] = replayed;
        control->published = published;
      },
      evaluated, metal::HostStepGpu::Idle,
      [batch, layer] {
        for (auto remaining = std::span<const Job>(batch->jobs); !remaining.empty();) {
          const auto jobs = remaining.first(remaining.front().group->specs.size());
          remaining = remaining.subspan(jobs.size());
          if (jobs.size() > 1 && !std::ranges::all_of(jobs, [](const Job &job) { return job.rows.empty(); }))
            std::fprintf(stderr, "moe-ane evaluation layer %u group %zu success %d\n", layer, jobs.size(),
                         jobs.front().succeeded);
        }
        for (const auto &job : batch->jobs)
          if (!job.rows.empty())
            std::fprintf(stderr, "moe-ane layer %u expert %u rows %zu capacity %u device %s\n", layer,
                         job.spec.expert, job.rows.size(), job.spec.rows, job.succeeded ? "ANE" : "GPU-fallback");
      },
      [&] { passes(MOE_TILES_RESIDENT, buffers); }, {stage.rows, stage.routes, stage.tiles, stage.control});
  // Phase 3, on the GPU: the published rows into the expert output, then the
  // passes over the tiles left to replay, on the stage's list and count. The
  // merge runs on its whole grid whatever the stage holds, which it reads:
  // its threads return where nothing is published, and disarm the replay
  // where the stage is another step's (above).
  graph.add("moe_merge_rows", {stage.rows, stage.routes, scratch.expertOutput, stage.control},
            MoeMergeRowsParams{shape.hiddenSize, stagedRows, block, 0, serial}, mergeGrid);
  if (probe.split)
    graph.split();
  MoeBuffers replay = buffers;
  replay.scratch.tileDescriptors = stage.tiles;
  replay.scratch.tileCount = stage.control;
  passes(MOE_TILES_ALL, replay);
}
} // namespace splash::ops
