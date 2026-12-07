#include "MoeFixture.hpp"
#include "ane/ProgramInstrumentation.hpp"
#include "ops/HotExperts.hpp"

#include <cstdio>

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
  return 0;
}
