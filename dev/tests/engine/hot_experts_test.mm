#include "MoeFixture.hpp"
#include "ane/ProgramInstrumentation.hpp"
#include "ops/HotExperts.hpp"

#include <cstdio>
#include <limits>

using namespace splash;
using namespace moe_fixture;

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
  return 0;
}
