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
  const auto plan = ops::MoE::plan(shape, rows, {.expertTile = ops::MoeExpertTile::M8, .ggufTile = tile});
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
  const auto baseline = run(nullptr);
  ops::HotExperts::configure("0:0:32,0:1:64");
  auto hot = ops::HotExperts::create(gpu, 1, 8);
  const auto result = run(hot.get());
  double error = 0, norm = 0;
  for (size_t i = 0; i < result.size(); ++i) {
    error += std::pow(result[i] - baseline[i], 2);
    norm += std::pow(baseline[i], 2);
  }
  const double relative = std::sqrt(error / norm);
  std::printf("ANE rows %llu, relative RMS error %.6f\n", (unsigned long long)hot->completedRows(), relative);
  if (hot->completedRows() != 96 || !(relative < 0.002))
    return 1;

  // The ANE submits successfully but publishes an infinity. The GPU must
  // replay precisely the withheld tiles and take over subsequent batches.
  ops::HotExperts::configure("0:0:32");
  ane::ProgramInstrumentation::arm({.poisonedEvaluation = 1});
  auto failing = ops::HotExperts::create(gpu, 1, 8);
  if (run(failing.get()) != baseline || run(failing.get()) != baseline || failing->completedRows() != 0)
    return 1;
  std::puts("GPU replay and subsequent GPU-only batch match baseline exactly");
  return 0;
}
