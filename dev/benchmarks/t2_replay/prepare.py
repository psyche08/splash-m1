"""Generate diagnostic-only sources, leaving the checkout and its build products alone."""
from pathlib import Path
import sys

repo = Path(sys.argv[1])
work = Path(sys.argv[2])
r = (repo / 'runtime/model/Runtime.cpp').read_text()
start = '  return *contents<uint32_t>(runtime.impl_->decodeArena->get(lane, DecodeTensor::RetainedRows), "retained rows");'
assert r.count(start) == 1
r = r.replace(start, r'''
  const Runtime::Impl &impl = *runtime.impl_;
  const auto &arena = *impl.decodeArena;
  const auto d = [&](DecodeTensor t) { return arena.get(lane,t); };
  const auto n = *contents<uint32_t>(d(DecodeTensor::DraftTreeSizes), "tree size");
  const auto result = *contents<uint32_t>(d(DecodeTensor::RetainedRows), "path");
  const auto rows = impl.laneRows(lane);
  const auto *score = contents<float>(d(DecodeTensor::DraftTreeScores), "scores");
  const auto *tree = contents<ops::TreeRow>(d(DecodeTensor::DraftTrees), "tree");
  const auto *source = contents<uint32_t>(arena.all(DecodeTensor::VerifySources), "sources") + rows.first;
  const auto *output = contents<uint32_t>(arena.all(DecodeTensor::OutputTokens), "selected") + rows.first;
  const auto *candidates = contents<uint32_t>(arena.all(DecodeTensor::Candidates), "candidates");
  if (lane != 0 || n > ExecutionLimits::targetVerifyRows || !n || !rows.rows) throw std::logic_error("invalid T2 tree");
  std::printf("T2TREE %u %u %u", n, rows.rows, result);
  for (uint32_t i = 0; i < n; ++i) std::printf(" %.9g", score[i*2+1]);
  for (uint32_t i = 0; i < rows.rows; ++i) std::printf(" %u", source[i]);
  uint32_t selected = 0;
  for (uint32_t i = 0; i < rows.rows; ++i) if (result & (1U << i)) {
    const uint32_t depth = tree[source[i]].depth;
    int rank = -1;
    if (depth < SPLASH_DRAFT_PROPOSAL_TOKENS) {
      const auto *ids = candidates + depth * SPLASH_DRAFT_CANDIDATES;
      const auto *found = std::find(ids, ids + SPLASH_DRAFT_CANDIDATES, output[selected]);
      rank = found == ids + SPLASH_DRAFT_CANDIDATES ? 0 : 1 + static_cast<int>(found - ids);
    }
    std::printf(" %d", rank);
    ++selected;
  }
  std::printf("\n");
  return result;''')
(work/'RuntimeT2.cpp').write_text(r)
r = (repo/'dev/benchmarks/decode_profile.mm').read_text()
needle='      // Warm prefill and B1 decode with real work before measuring.'
assert r.count(needle)==1
r=r.replace(needle, r'''
      if (widths == 1) {
        struct Arm { uint32_t rows; float floor; };
        const std::array<Arm,8> arms = {{{1,0},{2,0},{3,0},{8,0},{8,.025f},{8,.075f},{8,.15f},{8,.30f}}};
        Lane &lane = lanes[0];
        auto active = std::span<Lane>(&lane,1);
        for (uint32_t arm = 0; arm < arms.size(); ++arm) {
          // Discard early kernel creation and the first lookup in every width class.
          model::RuntimeInstrumentation::forceStepRows(executor, arms[arm].rows,arms[arm].floor);
          prefill(executor,lane,prompts.front(),answer);
          (void)decodeCycle(backend,executor,active);
          executor.end(lane.id);
        }
        for (uint32_t rep=0; rep<2; ++rep) {
          for (uint32_t kind=0; kind<prompts.size(); ++kind) {
            for (uint32_t j=0; j<arms.size(); ++j) {
              const uint32_t a = rep ? (arms.size() + kind - j) % arms.size() : (kind+j)%arms.size();
              const Arm arm = arms[a];
              model::RuntimeInstrumentation::forceStepRows(executor,arm.rows,arm.floor);
              lane.finished = false;
              outputDigest = 0xcbf29ce484222325ULL;
              prefill(executor,lane,prompts[kind],answer);
              for (uint32_t i=0; i<cycles && !lane.finished; ++i) {
                const CycleTiming t=decodeCycle(backend,executor,active);
                (void)model::RuntimeInstrumentation::lastRetainedRows(executor,0);
                std::printf("T2CYCLE %u %u %u %.9g %u %llu %.9g %.9g\n",rep,kind,arm.rows,arm.floor,i,
                    static_cast<unsigned long long>(t.tokens),t.wallSeconds*1000,t.gpuSeconds*1000);
              }
              std::printf("T2END %u %u %u %.9g %u %016llx %u\n",rep,kind,arm.rows,arm.floor,
                  lane.answered,static_cast<unsigned long long>(outputDigest),static_cast<unsigned>(lane.finished));
              executor.end(lane.id);
              std::fflush(stdout);
            }
          }
        }
        return 0;
      }
'''+needle)
(work/'ProfileT2.mm').write_text(r)
