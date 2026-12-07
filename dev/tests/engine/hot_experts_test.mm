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
  auto run = [&](ops::HotExperts *hot) {
    metal::CommandGraph graph;
    ops::MoE::addRouting(graph, b.moe, model.weights, plan);
    ops::MoE::addRouted(graph, b.moe, model.weights, plan, nullptr, hot, 0);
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
  const double partialError = relativeError(run(partial.get()));
  std::printf("partially occupied group: %llu rows, relative RMS error %.6f\n",
              (unsigned long long)partial->completedRows(), partialError);
  if (partial->completedRows() != 56 || partial->completedEvaluations() != 1 || !(partialError < 0.002))
    return 1;
  return 0;
}
