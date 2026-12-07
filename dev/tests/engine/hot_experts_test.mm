#include "MoeFixture.hpp"
#include "TestMethodReplacement.hpp"
#include "ane/ProgramInstrumentation.hpp"
#include "ops/HotExperts.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <atomic>
#include <bit>
#include <cstdio>
#include <limits>
#include <optional>

using namespace splash;
using namespace moe_fixture;

namespace {

// A command buffer that fails ahead of a host step, as metal_backend_test.mm
// makes one: armed with a host step's value (its place among its command's
// host steps, from 1), the buffer that would raise the steps' event to it runs
// and never signals, and reports a failure from its end on. The backend's
// runner then skips the step, and every later one of the command.
std::atomic<uint64_t> failingSignal{0};
std::atomic<void *> failedBuffer{nullptr};
IMP originalSignalEncoding = nullptr, originalBufferStatus = nullptr, originalBufferError = nullptr;

float fromBits(uint16_t bits) { return float(std::bit_cast<__bf16>(bits)); }

void failBeforeHostStep(id command, SEL selector, id<MTLSharedEvent> event, uint64_t value) {
  uint64_t armed = value;
  if (!value || !failingSignal.compare_exchange_strong(armed, 0)) {
    reinterpret_cast<void (*)(id, SEL, id<MTLSharedEvent>, uint64_t)>(originalSignalEncoding)(command, selector, event,
                                                                                               value);
    return;
  }
  [command addCompletedHandler:^(id<MTLCommandBuffer> ended) {
    failedBuffer.store((__bridge void *)ended);
  }];
}
MTLCommandBufferStatus failedBufferStatus(id command, SEL selector) {
  if ((__bridge void *)command == failedBuffer.load())
    return MTLCommandBufferStatusError;
  return reinterpret_cast<MTLCommandBufferStatus (*)(id, SEL)>(originalBufferStatus)(command, selector);
}
NSError *failedBufferError(id command, SEL selector) {
  if ((__bridge void *)command == failedBuffer.load())
    return [NSError errorWithDomain:MTLCommandBufferErrorDomain
                               code:MTLCommandBufferErrorPageFault
                           userInfo:@{NSLocalizedDescriptionKey : @"test fault before a signal"}];
  return reinterpret_cast<NSError *(*)(id, SEL)>(originalBufferError)(command, selector);
}

// Why a hot layer's classify step does not run to its end: it throws at a
// tile count past its plan's, an earlier host step of its command threw, or
// the command buffer before it failed. None: it runs. Or it runs to its end
// and the layer's evaluate step does not, the buffer that signals that step
// failed (Evaluate). Or it throws at the mark of a false disarm: every step
// of layer 0 ran, and a host step of the test's then gave the stage's control
// another serial ahead of layer 0's merge, which so took its own layer's
// stage for another step's (Disarmed).
enum class Cause { None, TileCount, EarlierStep, FailedBuffer, Evaluate, Disarmed };
// Where layer 1 finds the stage layer 0 left, and which layer's expert
// outputs are read: layer 1's, the first hot layer of the command after layer
// 0's (Later) or the layer after layer 0 in one command (Same); or layer 2's,
// the hot layer after layer 1 in a command of the three with a buffer break
// after each layer's work, as GPU families 7 and 8 encode a prefill (Broken).
// Or, in the command after layer 0's, layer 1's rows run as the profile's
// layer 0 again: the layer index of the step that armed the stage (Again).
enum class Place { Later, Same, Broken, Again };

// What a classify step throws at a stage a merge marked (ops/HotExperts.cpp),
// as its command's failure names it.
constexpr const char *kDisarmedStage =
    "host step failed: MoE hot stage disarmed by the merge of a layer whose classify step ran";

// The merge of a command's hot layer `index`, counted among its hot layers
// from 0, or none: it binds the control of its layer's stage last, and its
// parameters hold the serial of its layer's step.
const metal::ComputeDispatch *mergeOf(const metal::Command &command, size_t index) {
  for (const metal::ComputeDispatch &dispatch : command.dispatches)
    if (dispatch.pipelineName == "moe_merge_rows" && dispatch.buffers.size() == 4 && dispatch.bytes.size() == 1 &&
        !index--)
      return &dispatch;
  return nullptr;
}

// The command of `graph` with one more host step, ahead of its first merge
// and after the evaluate step and the cold passes of that merge's layer: it
// gives the control of the layer's stage a serial no step has. `events`
// holds the command's steps. No command where the graph has no merge.
std::optional<metal::Command> withOtherSerial(const metal::CommandGraph &graph, std::vector<metal::EventStep> &events) {
  const metal::Command command = graph.command();
  const metal::ComputeDispatch *merge = mergeOf(command, 0);
  if (!merge)
    return std::nullopt;
  const metal::MetalBuffer control = merge->buffers[3].buffer;
  metal::EventStep step;
  step.before = static_cast<size_t>(merge - command.dispatches.data());
  step.kind = metal::EventStep::Kind::Host;
  step.work = [control] {
    auto *written = static_cast<MoeHotControl *>(control.contents());
    written->serial = ~written->serial;
  };
  step.writes = {control};
  events.assign(command.events.begin(), command.events.end());
  events.insert(std::ranges::find_if(events, [&](const metal::EventStep &later) { return later.before > step.before; }),
                step);
  return metal::Command{command.dispatches, events};
}

// Hot layers of one scratch, and so of one stage, after one that left the
// stage armed. Layer 0 routes forty rows to expert 0, twenty-four to expert 2
// and nine to expert 6, in two groups: its fused group's evaluation is
// poisoned, so it publishes expert 0's forty rows and leaves expert 2's three
// tiles to replay. Layers 1 and 2, of other rows each, route the forty rows
// to expert 6 and the nine to expert 0, so that the grouped rows of layer
// 0's published rows and of its tiles are other experts' in their grouping.
// With a cause, layer 1's classify step does not run to its end and no step
// after it runs. The command fails, and the expert outputs of the layer read
// are, bit for bit, the GPU's own of that layer, whatever the stage holds:
// layer 1's from an expert output of a value no pass computes, layer 2's from
// layer 1's. A merge of the stage's rows would put layer 0's rows of expert 0
// over them, and a replay of its tiles expert 2's outputs of rows routed to
// expert 6. With no cause every step runs, and the layer read merges its own
// fifty-six rows, from the marked value: a merge that took its stage for
// another's would leave them marked.
// As layer 0 again, layer 1's rows run under the serial of another step and
// the layer index of the one that armed the stage, with layer 0's one group
// left, its fused group stopped: a guard by the layer, or by a number that
// starts again with each graph, would take the stage for the step's own.
// Where the classify step runs to its end and the evaluate step does not,
// the stage is the layer's own, with nothing published: the replay passes
// run every hot tile, from the marked value, and a merge that disarmed them
// would leave those rows marked.
// A false disarm of layer 0 leaves its sixty-four hot rows marked in a
// command that succeeds with its forty rows counted, which the command after
// it shows (Later): the classify step of layer 1, the next on the stage,
// throws at the mark and fails its command.
bool staleStage(const char *library, Cause cause, Place place) {
  metal::MetalBackend gpu(library);
  constexpr uint32_t rows = 73, hidden = 256;
  ops::MoeShape shape{hidden, 8, 8, 256};
  auto model = makeModel(gpu, shape, GGUF_FMT_AF4G64, true, true);
  shape.expertsPerToken = 1;
  std::vector<float> router(size_t(shape.experts) * hidden);
  router[0] = router[2 * hidden + 1] = router[6 * hidden + 2] = 1;
  model.weights.router = floatSegment(gpu, router, shape.experts, hidden);
  const auto tile = gpu.capabilities().appleGpuFamily < 9 ? ops::MoeGgufTile::Mma : ops::MoeGgufTile::Staged;
  const auto plan = ops::MoE::plan(shape, rows, {.expertTile = ops::MoeExpertTile::M8, .ggufTile = tile});
  Buffers b;
  allocate(gpu, b, plan);
  b.moe.residual = bfloatBuffer(gpu, activations(rows * hidden), "residual");
  b.moe.output = zeros(gpu, rows * hidden * 2, "output");
  // A layer's buffers: the scratch, and rows of its own, whose first three
  // columns pick the row's expert.
  const auto layerBuffers = [&](bool swapped) {
    auto inputs = activations(size_t(rows) * hidden);
    for (uint32_t r = 0; r < rows; ++r) {
      const auto id = (17 * r) % rows;
      inputs[r * hidden + (swapped ? 2 : 0)] = id < 40;
      inputs[r * hidden + 1] = id >= 40 && id < 64;
      inputs[r * hidden + (swapped ? 0 : 2)] = id >= 64;
    }
    ops::MoeBuffers layer = b.moe;
    layer.input = bfloatBuffer(gpu, inputs, "layer input");
    return layer;
  };
  const std::array<ops::MoeBuffers, 3> layers{layerBuffers(false), layerBuffers(true), layerBuffers(true)};
  const uint32_t last = place == Place::Broken ? 2 : 1;
  // Whether layer 0 runs in a command of its own, ahead of the others'.
  const bool apart = place == Place::Later || place == Place::Again;
  const ops::MoeScratch &scratch = b.moe.scratch;
  const size_t expertElements = scratch.expertOutput.sizeBytes() / 2;
  const size_t groupedElements = size_t(rows) * shape.routesPerToken() * hidden;
  constexpr uint16_t marker = 0x4780; // 65536 in bf16.
  const auto mark = [&] {
    std::fill_n(static_cast<uint16_t *>(scratch.expertOutput.contents()), expertElements, marker);
  };
  // What a layer left: each route's expert and its expert output, a row's
  // two routes one after another, as the grouping gives a route another
  // grouped row from one run to the next; the expert output past the grouped
  // rows, which no pass writes; the layer's output rows; and whether a
  // grouped row holds the marked value, as one no pass wrote does.
  struct Rows {
    std::vector<uint32_t> experts;
    std::vector<uint16_t> routed, past, output;
    bool marked = false;
    bool operator==(const Rows &) const = default;
  };
  const uint32_t routes = rows * shape.routesPerToken();
  const auto read = [&] {
    const auto *expert = static_cast<const uint16_t *>(scratch.expertOutput.contents());
    const auto *output = static_cast<const uint16_t *>(b.moe.output.contents());
    const auto *groupedRow = static_cast<const uint32_t *>(scratch.routeRows.contents());
    const auto *selected = static_cast<const uint32_t *>(scratch.selectedExperts.contents());
    Rows left{{selected, selected + routes},
              {},
              {expert + groupedElements, expert + expertElements},
              {output, output + rows * hidden},
              std::find(expert, expert + groupedElements, marker) != expert + groupedElements};
    for (uint32_t route = 0; route < routes; ++route) {
      if (groupedRow[route] >= routes)
        return Rows{};
      left.routed.insert(left.routed.end(), expert + size_t(groupedRow[route]) * hidden,
                         expert + size_t(groupedRow[route] + 1) * hidden);
    }
    return left;
  };
  // The GPU's own of the layer read, every grouped row computed.
  if (groupedElements > expertElements)
    return false;
  mark();
  {
    metal::CommandGraph graph;
    ops::MoE::addRouting(graph, layers[last], model.weights, plan);
    ops::MoE::addRouted(graph, layers[last], model.weights, plan, nullptr, nullptr, last);
    (void)gpu.submitCommandAsync(graph.command()).wait();
  }
  const Rows baseline = read();
  if (baseline.routed.empty() || baseline.marked)
    return false;

  ops::HotExperts::configure("group3/0:2:32,0:6:32,0:0:64,1:2:32,1:6:32,1:0:64,2:2:32,2:6:32,2:0:64");
  ane::ProgramInstrumentation::arm({.poisonedEvaluation = 1});
  auto hot = ops::HotExperts::create(gpu, 3, 8);
  const auto addLayer = [&](metal::CommandGraph &graph, uint32_t layer, const std::function<void()> &between = {}) {
    ops::MoE::addRouting(graph, layers[layer], model.weights, plan);
    if (between)
      graph.host(between);
    ops::MoE::addRouted(graph, layers[layer], model.weights, plan, nullptr, hot.get(),
                       place == Place::Again ? 0 : layer);
    if (place == Place::Broken && layer < last)
      graph.split();
  };
  const auto hostSteps = [](const metal::CommandGraph &graph) {
    return static_cast<uint64_t>(std::ranges::count(graph.command().events, metal::EventStep::Kind::Host,
                                                    &metal::EventStep::kind));
  };
  metal::CommandGraph graph;
  // The steps of the command whose merge is given another serial.
  std::vector<metal::EventStep> otherSerial;
  if (apart) {
    metal::CommandGraph before;
    addLayer(before, 0);
    if (cause == Cause::Disarmed) {
      // The false disarm shows in nothing the host counts: the command
      // succeeds with layer 0's forty rows published, and leaves them and
      // expert 2's twenty-four, neither merged nor replayed, as marked.
      const auto command = withOtherSerial(before, otherSerial);
      if (!command)
        return false;
      mark();
      (void)gpu.submitCommandAsync(*command).wait();
      if (!gpu.healthy() || !read().marked)
        return false;
    } else {
      (void)gpu.submitCommandAsync(before.command()).wait();
    }
    if (hot->completedRows() != 40 || hot->completedEvaluations() != 1)
      return false;
  } else {
    addLayer(graph, 0);
  }
  // A host step marks the expert output once the layers before it ended:
  // ahead of the last layer where every step runs, and else ahead of layer
  // 1's classify step, where it also makes the cause. After the layer's
  // grouping, a tile count past the plan's, which the classify step refuses
  // and no pass beside or after it reads (the cold passes run on the resident
  // tiles' count and grids); or ahead of its routing, a throw, or nothing:
  // for the buffer that holds the routing to fail, for the one after the
  // classify step, which signals the evaluate step, to fail, or for the
  // classify step to find the mark.
  auto *count = static_cast<MoeTileCount *>(scratch.tileCount.contents());
  const uint32_t tooMany = plan.maximumTiles() + 1;
  const uint32_t markedLayer = cause == Cause::None ? last : 1;
  for (uint32_t layer = 1; layer < markedLayer; ++layer)
    addLayer(graph, layer);
  if (cause == Cause::TileCount) {
    addLayer(graph, markedLayer, [&, count] {
      mark();
      count->tiles = tooMany;
    });
  } else {
    graph.host([&, cause] {
      mark();
      if (cause == Cause::EarlierStep)
        throw std::runtime_error("test host failure");
    });
    const uint64_t classify = hostSteps(graph) + 1;
    addLayer(graph, markedLayer);
    if (cause == Cause::FailedBuffer)
      failingSignal = classify;
    if (cause == Cause::Evaluate)
      failingSignal = classify + 1;
  }
  for (uint32_t layer = markedLayer + 1; layer <= last; ++layer)
    addLayer(graph, layer);
  // Layer 0's merge of the command that holds it with the others' is the
  // command's first.
  std::optional<metal::Command> command = graph.command();
  if (cause == Cause::Disarmed && !apart)
    command = withOtherSerial(graph, otherSerial);
  if (!command)
    return false;
  std::string failure;
  {
    id<MTLCommandBuffer> probe = [[MTLCreateSystemDefaultDevice() newCommandQueue] commandBuffer];
    std::optional<test::MethodReplacement> signal, status, error;
    if (cause == Cause::FailedBuffer || cause == Cause::Evaluate) {
      signal.emplace(probe, @selector(encodeSignalEvent:value:), reinterpret_cast<IMP>(failBeforeHostStep));
      originalSignalEncoding = signal->original;
      status.emplace(probe, @selector(status), reinterpret_cast<IMP>(failedBufferStatus));
      originalBufferStatus = status->original;
      error.emplace(probe, @selector(error), reinterpret_cast<IMP>(failedBufferError));
      originalBufferError = error->original;
    }
    try {
      (void)gpu.submitCommandAsync(*command).wait();
    } catch (const std::exception &thrown) {
      failure = thrown.what();
    }
  }
  const bool armed = failingSignal.exchange(0) != 0;
  failedBuffer.store(nullptr);
  const Rows result = read();
  const char *where = place == Place::Later    ? "the command before"
                      : place == Place::Same   ? "the layer before it"
                      : place == Place::Broken ? "the layer before it, a buffer break a layer"
                                               : "the same layer in the command before";
  if (cause == Cause::None) {
    // Every layer ran. Of the last, expert 2's twenty-four rows and
    // thirty-two of expert 6's are the ANE's, about as far from the GPU's as
    // the ANE's rows of the cases above, where a row of another layer or
    // route would lie as far off as its norm; every other route's are the
    // GPU's own, and no grouped row is left as marked.
    size_t differing = 0;
    double error = 0, norm = 0;
    for (uint32_t route = 0; route < routes && result.routed.size() == baseline.routed.size(); ++route) {
      const auto from = result.routed.begin() + size_t(route) * hidden;
      const auto own = baseline.routed.begin() + size_t(route) * hidden;
      if (std::equal(from, from + hidden, own))
        continue;
      ++differing;
      for (uint32_t column = 0; column < hidden; ++column) {
        const float value = fromBits(from[column]), expected = fromBits(own[column]);
        error += std::pow(value - expected, 2);
        norm += std::pow(expected, 2);
      }
    }
    const double relative = norm > 0 ? std::sqrt(error / norm) : std::numeric_limits<double>::infinity();
    std::printf("every step run, stage armed by %s: %zu routes' expert outputs differ from the GPU's, by a relative "
                "RMS error of %.6f, and %s\n",
                where, differing, relative,
                result.marked ? "grouped rows are left as marked" : "no grouped row is left as marked");
    if (!failure.empty())
      std::fprintf(stderr, "the command's failure: \"%s\"\n", failure.c_str());
    return failure.empty() && gpu.healthy() && hot->completedRows() == 40 + 56 * uint64_t{last} &&
           hot->completedEvaluations() == 1 + uint64_t{last} && !result.marked && differing == 56 && relative < 0.25 &&
           result.experts == baseline.experts && result.past == baseline.past;
  }
  const char *expected = cause == Cause::TileCount     ? "host step failed: invalid MoE tile count"
                         : cause == Cause::EarlierStep ? "host step failed: test host failure"
                         : cause == Cause::Disarmed    ? kDisarmedStage
                                                       : "test fault before a signal";
  const char *why = cause == Cause::TileCount      ? "classify step threw at its tile count"
                    : cause == Cause::EarlierStep  ? "classify step skipped after a step that threw"
                    : cause == Cause::FailedBuffer ? "classify step skipped after a failed buffer"
                    : cause == Cause::Evaluate     ? "evaluate step skipped after a failed buffer, its classify step run"
                                                   : "classify step threw at the mark of a merge given another serial";
  const bool failed = failure.find(expected) != std::string::npos && !gpu.healthy() && !armed;
  // Layer 0 published its rows and no later layer any.
  const bool published = hot->completedRows() == 40 && hot->completedEvaluations() == 1;
  // Where the evaluate step alone did not run, the stage holds what layer
  // 1's classify step wrote, its serial and nothing published: every hot
  // tile to replay and no mark, or, after layer 2's merge, none and the mark.
  bool classified = true;
  if (cause == Cause::Evaluate) {
    const metal::ComputeDispatch *merge = mergeOf(graph.command(), apart ? 0 : 1);
    const auto *control = merge ? static_cast<const MoeHotControl *>(merge->buffers[3].buffer.contents()) : nullptr;
    classified = control && control->serial == static_cast<const MoeMergeRowsParams *>(merge->bytes[0].data)->serial &&
                 !control->published &&
                 (place == Place::Broken ? !control->replay.tiles && control->disarmed
                                         : control->replay.tiles && !control->disarmed);
    if (!classified)
      std::fprintf(stderr, "the stage is not as layer 1's classify step and no evaluate step leave it\n");
  }
  std::printf("%s, stage armed by %s: the command %s, the %s expert outputs %s the GPU's\n", why, where,
              failed ? "failed" : "did not fail as expected", place == Place::Broken ? "next hot layer's" : "layer's",
              result == baseline ? "are" : "are not");
  if (!failed)
    std::fprintf(stderr, "the command's failure: \"%s\"\n", failure.c_str());
  return failed && published && classified && result == baseline;
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  metal::MetalBackend gpu(argv[1]);
  // Every row visits eight routed experts and the shared expert. Seventy-three
  // rows leave a tail for the GPU and fill the two different capacity tiers.
  constexpr uint32_t rows = 73, hidden = 256;
  const ops::MoeShape shape{hidden, 8, 8, 256};
  auto model = makeModel(gpu, shape, GGUF_FMT_AF4G64, true, true);
  const auto tile = gpu.capabilities().appleGpuFamily < 9 ? ops::MoeGgufTile::Mma : ops::MoeGgufTile::Staged;
  auto plan = ops::MoE::plan(shape, rows, {.expertTile = ops::MoeExpertTile::M8, .ggufTile = tile});
  Buffers b;
  allocate(gpu, b, plan);
  b.moe.input = bfloatBuffer(gpu, activations(rows * hidden), "input");
  b.moe.residual = bfloatBuffer(gpu, activations(rows * hidden), "residual");
  b.moe.output = zeros(gpu, rows * hidden * 2, "output");
  // The steps whose host steps were a hot layer's two, the classify step,
  // which alone has the runner spin for it (metal::EventStep::pickupSpin), and
  // the evaluate step; and whether any step had other host steps than those
  // two or none, a layer left to the GPU.
  size_t hotSteps = 0;
  bool otherSteps = false;
  auto run = [&](ops::HotExperts *hot) {
    metal::CommandGraph graph;
    ops::MoE::addRouting(graph, b.moe, model.weights, plan);
    ops::MoE::addRouted(graph, b.moe, model.weights, plan, nullptr, hot, 0);
    std::vector<std::chrono::nanoseconds> spins;
    for (const auto &event : graph.command().events)
      if (event.kind == metal::EventStep::Kind::Host)
        spins.push_back(event.pickupSpin);
    const auto none = std::chrono::nanoseconds::zero();
    if (hot && spins.size() == 2 && spins[0] > none && spins[1] == none)
      ++hotSteps;
    else if (!spins.empty())
      otherSteps = true;
    (void)gpu.submitCommandAsync(graph.command()).wait();
    const auto *p = static_cast<const __bf16 *>(b.moe.output.contents());
    return std::vector<float>(p, p + rows * hidden);
  };
  auto baseline = run(nullptr);
  ops::HotExperts::configure("0:0:32,0:1:64");
  auto hot = ops::HotExperts::create(gpu, 1, 8);
  const auto result = run(hot.get());
  auto relativeError = [&](const std::vector<float> &output) {
    double error = 0, norm = 0;
    for (size_t i = 0; i < output.size(); ++i) {
      error += std::pow(output[i] - baseline[i], 2);
      norm += std::pow(baseline[i], 2);
    }
    return std::sqrt(error / norm);
  };
  if (hot->completedRows() != 96 || hot->completedEvaluations() != 2 || !(relativeError(result) < 0.002))
    return 1;
  ops::HotExperts::configure("group3/0:0:32,0:2:32,0:6:32");
  auto grouped = ops::HotExperts::create(gpu, 1, 8);
  const double groupedError = relativeError(run(grouped.get()));
  std::printf("group of three: %llu rows, %llu evaluation, relative RMS error %.6f\n",
              (unsigned long long)grouped->completedRows(), (unsigned long long)grouped->completedEvaluations(), groupedError);
  if (grouped->completedRows() != 96 || grouped->completedEvaluations() != 1 || !(groupedError < 0.002))
    return 1;

  // The ANE submits successfully but publishes an infinity. The GPU must
  // replay precisely the withheld tiles and take over subsequent batches.
  ane::ProgramInstrumentation::arm({.poisonedEvaluation = 1});
  auto failing = ops::HotExperts::create(gpu, 1, 8);
  if (run(failing.get()) != baseline || run(failing.get()) != baseline || failing->completedRows() != 0)
    return 1;
  std::puts("GPU replay and subsequent GPU-only batch match baseline exactly");
  // Two groups of token rows select different experts. The third expert
  // stays below half capacity, and the first expert overflows to Metal.
  auto sparse = shape;
  sparse.expertsPerToken = 1;
  plan = ops::MoE::plan(sparse, rows, {.expertTile = ops::MoeExpertTile::M8, .ggufTile = tile});
  std::vector<float> router(size_t(shape.experts) * hidden);
  router[0] = router[2 * hidden + 1] = router[6 * hidden + 2] = 1;
  model.weights.router = floatSegment(gpu, router, shape.experts, hidden);
  auto inputs = activations(size_t(rows) * hidden);
  for (uint32_t r = 0; r < rows; ++r) {
    const auto id = (17 * r) % rows;
    inputs[r * hidden] = id < 40;
    inputs[r * hidden + 1] = id >= 40 && id < 64;
    inputs[r * hidden + 2] = id >= 64;
  }
  b.moe.input = bfloatBuffer(gpu, inputs, "sparse input");
  auto partial = ops::HotExperts::create(gpu, 1, 8);
  baseline = run(nullptr);
  // A token's row holds its one expert's output, and the shared expert's,
  // which is the GPU's. How many of `output`'s rows differ from the
  // baseline's, or none where one of them is a token's whose id `gpu` names:
  // one of an expert whose rows the ANE published none of.
  auto publishedRows = [&](const std::vector<float> &output, bool (*gpu)(uint32_t)) {
    size_t differing = 0;
    for (uint32_t r = 0; r < rows; ++r) {
      if (std::equal(output.begin() + r * hidden, output.begin() + (r + 1) * hidden, baseline.begin() + r * hidden))
        continue;
      if (gpu((17 * r) % rows))
        return size_t{0};
      ++differing;
    }
    return differing;
  };
  const auto thirdExpert = [](uint32_t id) { return id >= 64; };
  const auto partialResult = run(partial.get());
  const double partialError = relativeError(partialResult);
  std::printf("partially occupied group: %llu rows, relative RMS error %.6f\n",
              (unsigned long long)partial->completedRows(), partialError);
  if (partial->completedRows() != 56 || partial->completedEvaluations() != 1 || !(partialError < 0.002))
    return 1;
  // The merge moves the staged rows the layer gave a grouped row, and no
  // other: 56 of the 96, to the rows of the first two experts' tokens.
  if (const size_t merged = publishedRows(partialResult, thirdExpert); !merged || merged > 56)
    return 1;
  // Two groups in one layer, the fused one's evaluation poisoned: the first
  // expert's 40 rows fill a group of their own, which publishes them, and the
  // GPU replays the second expert's tiles alone, exactly. The next batch
  // leaves the stopped group to the cold passes.
  ops::HotExperts::configure("group3/0:2:32,0:6:32,0:0:64");
  ane::ProgramInstrumentation::arm({.poisonedEvaluation = 1});
  auto mixed = ops::HotExperts::create(gpu, 1, 8);
  const auto firstExpert = [](uint32_t id) { return id >= 40; };
  for (uint64_t batch = 1; batch <= 2; ++batch) {
    const auto result = run(mixed.get());
    const size_t merged = publishedRows(result, firstExpert);
    if (!merged || merged > 40 || mixed->completedRows() != 40 * batch || mixed->completedEvaluations() != batch ||
        !(relativeError(result) < 0.002))
      return 1;
  }
  std::puts("GPU replay of a poisoned group beside a published one matches baseline exactly");
  // A layer leaves the stage nothing of the layer before it: after one that
  // staged the third expert's rows, where it has 40 tokens and the first
  // nine, this one merges the first two experts' rows alone again.
  for (uint32_t r = 0; r < rows; ++r)
    std::swap(inputs[r * hidden], inputs[r * hidden + 2]);
  b.moe.input = bfloatBuffer(gpu, inputs, "swapped sparse input");
  static_cast<void>(run(partial.get()));
  if (partial->completedRows() != 56 + 56)
    return 1;
  for (uint32_t r = 0; r < rows; ++r)
    std::swap(inputs[r * hidden], inputs[r * hidden + 2]);
  b.moe.input = bfloatBuffer(gpu, inputs, "sparse input");
  const auto again = run(partial.get());
  if (const size_t merged = publishedRows(again, thirdExpert);
      !merged || merged > 56 || partial->completedRows() != 3 * 56 || !(relativeError(again) < 0.002))
    return 1;
  std::puts("partially occupied group merges its own rows alone after another layer");
  // The eight steps above with a group to evaluate took the two host steps;
  // the baselines and the batch after a layer's one group stopped took none.
  if (hotSteps != 8 || otherSteps)
    return 1;
  std::puts("a hot layer's classify step alone has the runner spin for it");

  // The merge over two column parts. The cases above are 256 wide, where
  // moe_merge_rows runs one part of 256 columns a block of rows; 512 wide it
  // runs two (its grid's y), the second from column 256 of the staged and of
  // the grouped rows. Every row visits the eight experts again. A run starts
  // from an expert output of a value no pass computes, so that a published
  // row the merge left out of a part, as a tile no pass ran, shows, where the
  // GPU's value of the run before would hide it: the baseline is the same
  // from that value as from zeros.
  constexpr uint32_t wide = 512;
  const ops::MoeShape wideShape{wide, 8, 8, 256};
  auto wideModel = makeModel(gpu, wideShape, GGUF_FMT_AF4G64, true, true);
  const auto widePlan = ops::MoE::plan(wideShape, rows, {.expertTile = ops::MoeExpertTile::M8, .ggufTile = tile});
  Buffers w;
  allocate(gpu, w, widePlan);
  w.moe.input = bfloatBuffer(gpu, activations(rows * wide), "wide input");
  w.moe.residual = bfloatBuffer(gpu, activations(rows * wide), "wide residual");
  w.moe.output = zeros(gpu, rows * wide * 2, "wide output");
  // A wide run's output rows, and its routes' experts and expert outputs, a
  // row's nine routes one after another: the grouping gives a route another
  // grouped row from one run to the next.
  struct WideRun {
    std::vector<float> output, routed;
    std::vector<uint32_t> experts;
    bool operator==(const WideRun &) const = default;
  };
  const uint32_t routes = rows * wideShape.routesPerToken();
  // Whether the last wide run's command holds a merge on a grid of two parts.
  bool twoParts = false;
  auto runWide = [&](ops::HotExperts *hot, bool marked = true) {
    const ops::MoeScratch &scratch = w.moe.scratch;
    if (marked) // 65536 in bf16.
      std::fill_n(static_cast<uint16_t *>(scratch.expertOutput.contents()), scratch.expertOutput.sizeBytes() / 2,
                  uint16_t{0x4780});
    metal::CommandGraph graph;
    ops::MoE::addRouting(graph, w.moe, wideModel.weights, widePlan);
    ops::MoE::addRouted(graph, w.moe, wideModel.weights, widePlan, nullptr, hot, 0);
    twoParts = std::ranges::any_of(graph.command().dispatches, [](const metal::ComputeDispatch &dispatch) {
      return dispatch.pipelineName == "moe_merge_rows" && dispatch.threadgroups.y == 2;
    });
    (void)gpu.submitCommandAsync(graph.command()).wait();
    const auto *output = static_cast<const __bf16 *>(w.moe.output.contents());
    const auto *grouped = static_cast<const __bf16 *>(scratch.expertOutput.contents());
    const auto *groupedRow = static_cast<const uint32_t *>(scratch.routeRows.contents());
    const auto *expert = static_cast<const uint32_t *>(scratch.selectedExperts.contents());
    WideRun run{{output, output + rows * wide}, {}, {expert, expert + routes}};
    for (uint32_t route = 0; route < routes; ++route)
      run.routed.insert(run.routed.end(), grouped + size_t(groupedRow[route]) * wide,
                        grouped + size_t(groupedRow[route] + 1) * wide);
    return run;
  };
  const auto fromZeros = runWide(nullptr, false);
  const auto wideBaseline = runWide(nullptr);
  if (wideBaseline != fromZeros || twoParts)
    return 1;
  // The relative RMS error against the baseline of each part's columns: of
  // the output, as the cases above take the whole output's, and of the expert
  // outputs of the routes to the experts `hot` names; an infinity for these
  // where the run routed otherwise or a route to another expert is not the
  // baseline's bit for bit.
  struct PartErrors {
    std::array<double, 2> output{}, routed{};
  };
  auto partErrors = [&](const WideRun &run, bool (*hot)(uint32_t)) {
    PartErrors errors;
    for (uint32_t part = 0; part < 2; ++part) {
      double error = 0, norm = 0;
      for (uint32_t r = 0; r < rows; ++r)
        for (size_t i = size_t(r) * wide + part * 256, end = i + 256; i < end; ++i) {
          error += std::pow(run.output[i] - wideBaseline.output[i], 2);
          norm += std::pow(wideBaseline.output[i], 2);
        }
      errors.output[part] = std::sqrt(error / norm);
      error = norm = 0;
      for (uint32_t route = 0; route < routes; ++route) {
        const auto from = run.routed.begin() + size_t(route) * wide + part * 256;
        const auto expected = wideBaseline.routed.begin() + size_t(route) * wide + part * 256;
        if (!hot(wideBaseline.experts[route])) {
          if (!std::equal(from, from + 256, expected))
            error = std::numeric_limits<double>::infinity();
          continue;
        }
        for (uint32_t column = 0; column < 256; ++column) {
          error += std::pow(from[column] - expected[column], 2);
          norm += std::pow(expected[column], 2);
        }
      }
      errors.routed[part] =
          run.experts == wideBaseline.experts ? std::sqrt(error / norm) : std::numeric_limits<double>::infinity();
    }
    return errors;
  };
  // Whether both parts hold the ANE's rows. The output's error is within the
  // bound of the cases above, and not zero, as the GPU's own rows' would be.
  // That bounds little of a merged row: the routes add to this output about
  // three thousandths of its norm, and a part merged from the other part's
  // columns stays within it. The routes' own error tells: on this fixture the
  // ANE's rows lie about a tenth of their norm off the GPU's, alike in both
  // parts, and a row merged from another part or row as far off as its norm.
  const auto merged = [](const PartErrors &errors) {
    const auto [least, most] = std::ranges::minmax(errors.routed);
    return std::ranges::all_of(errors.output, [](double error) { return error > 0 && error < 0.002; }) && least > 0 &&
           most < 0.25 && most < 1.25 * least;
  };
  // Two groups of one expert. The first expert's 73 rows leave 55 of its
  // staged rows without a grouped row; the second fills its 32.
  ops::HotExperts::configure("0:0:128,0:1:32");
  auto wideHot = ops::HotExperts::create(gpu, 1, 8);
  const auto wideErrors = partErrors(runWide(wideHot.get()), [](uint32_t expert) { return expert < 2; });
  std::printf("two column parts: %llu rows, %llu evaluations, relative RMS error %.6f and %.6f, of their experts' "
              "rows %.6f and %.6f\n",
              (unsigned long long)wideHot->completedRows(), (unsigned long long)wideHot->completedEvaluations(),
              wideErrors.output[0], wideErrors.output[1], wideErrors.routed[0], wideErrors.routed[1]);
  if (!twoParts || wideHot->completedRows() != 105 || wideHot->completedEvaluations() != 2 || !merged(wideErrors))
    return 1;
  // The first expert's evaluation poisoned: the GPU replays its tiles, to the
  // bit, beside the merge of the second's rows, which lie behind its staged
  // rows.
  ane::ProgramInstrumentation::arm({.poisonedEvaluation = 1});
  auto wideMixed = ops::HotExperts::create(gpu, 1, 8);
  const auto mixedErrors = partErrors(runWide(wideMixed.get()), [](uint32_t expert) { return expert == 1; });
  std::printf("two column parts beside a poisoned group: %llu rows, relative RMS error %.6f and %.6f, of their "
              "expert's rows %.6f and %.6f\n",
              (unsigned long long)wideMixed->completedRows(), mixedErrors.output[0], mixedErrors.output[1],
              mixedErrors.routed[0], mixedErrors.routed[1]);
  if (!twoParts || wideMixed->completedRows() != 32 || wideMixed->completedEvaluations() != 1 || !merged(mixedErrors))
    return 1;
  // A group of three whose one evaluation is poisoned: the GPU replays every
  // hot tile over both parts, exactly, and takes the next batch whole, with
  // no merge.
  ops::HotExperts::configure("group3/0:0:32,0:2:32,0:6:32");
  ane::ProgramInstrumentation::arm({.poisonedEvaluation = 1});
  auto wideFailing = ops::HotExperts::create(gpu, 1, 8);
  if (runWide(wideFailing.get()) != wideBaseline || !twoParts || runWide(wideFailing.get()) != wideBaseline ||
      twoParts || wideFailing->completedRows() != 0)
    return 1;
  std::puts("GPU replay over two column parts matches baseline exactly");

  // Hot layers on the stage another left armed, layer 1's classify step run
  // to its end or not: every case runs, so that one run names each that
  // fails. The layer index of the step that armed the stage takes a classify
  // step that does not run; the false disarm, one that would.
  size_t failed = 0;
  for (const Place place : {Place::Same, Place::Broken})
    failed += !staleStage(argv[1], Cause::None, place);
  for (const Cause cause : {Cause::TileCount, Cause::EarlierStep, Cause::FailedBuffer})
    for (const Place place : {Place::Later, Place::Same, Place::Broken, Place::Again})
      failed += !staleStage(argv[1], cause, place);
  for (const Cause cause : {Cause::Evaluate, Cause::Disarmed})
    for (const Place place : {Place::Later, Place::Same, Place::Broken})
      failed += !staleStage(argv[1], cause, place);
  if (failed) {
    std::printf("%zu of 20 cases of a hot layer on an armed stage failed\n", failed);
    return 1;
  }
  std::puts("a hot layer whose classify step did not run merges and replays nothing of the stage it finds, and one "
            "after a merge that refused its own layer's stage fails its command");
  return 0;
}
