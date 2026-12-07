#pragma once

#include "ops/MoE.hpp"

#include <string>

namespace splash::ops {

// The serving process selects its profile once, before creating a target.
// "trace" observes route counts only. A group3/ prefix packs same-capacity
// entries of one layer together. Each entry is layer:expert:rows.
// SPLASH_MOE_ANE_TIMING=1 in its environment, read with the profile, turns the
// timing probes of the hot layers on; 2 turns them on and gives each hot
// layer's merge a command buffer of its own, which times it.
class HotExperts final {
public:
  static void configure(std::string profile);
  static const std::string &profile();
  // With the timing probes on, writes a completed prefill command's
  // moe-ane-timing line: its times, and the parts of its hot layers.
  static void report(const metal::CommandTiming &command);
  static std::unique_ptr<HotExperts> create(metal::MetalBackend &backend, uint32_t layers, uint32_t experts);
  ~HotExperts();
  // The rows the ANE computed that reached an expert output, and the
  // evaluations it completed.
  uint64_t completedRows() const;
  uint64_t completedEvaluations() const;
  bool takes(uint32_t layer) const;
  // Immediately after the grouping of a step whose every route has its
  // grouped row: partition whole tiles, preserving first_row, beside the
  // gather, run the cold passes beside the ANE, whose host step stages its
  // rows and publishes them, and after both merge the published rows on Metal
  // and replay there the hot tiles of every evaluation that failed. `gather`
  // adds the step's gather: over the tiles, or with true the one that uses
  // neither the tiles nor their count, which the partition writes. `passes`
  // adds the passes of a range (MOE_TILES_*) over the tiles and the count of
  // the buffers it is given: the step's, or the step's with the tiles to
  // replay and their count in their place. A layer left to the GPU gathers
  // over the tiles ahead of its passes. Where the ANE's host step is skipped
  // or throws after the partition's step ran, the GPU replays every hot tile.
  // Where the partition's own step does not run to its end, in a command that
  // fails, the passes beside the ANE's step ran every tile, and the merge,
  // which knows by a serial that the layer's step did not write what it is
  // handed, moves no row and leaves the replay none: the layer's expert
  // outputs are the GPU's own, whatever the hot layer before it left
  // (HotExperts.cpp). A merge that did so to what its own layer's partition
  // wrote would leave that layer's hot tiles to no one: it marks what it
  // refused, and the next partition's step on the scratch throws at the
  // mark, which fails its command.
  // The backend's runner spins for the partition's host step through the
  // GPU's work from one hot layer to the next: a core is busy while a command
  // with hot layers runs. The spin assumes a free performance core. On a
  // quiet M1 Max, for 3763-token prompts, the prefill ran at 958.1 tokens a
  // second, against 955.5 on the GPU alone and 939.6 with the ANE's rows
  // merged in a host step and no spin, for 3.65 s of the engine's CPU time a
  // prompt against 1.27 s. With every core taken the gain reverses: sessions
  // of 4.8 to 5.2 s a prompt, against about 4.1 to 4.5 s of that build's.
  void add(metal::CommandGraph &graph, uint32_t layer, const MoeBuffers &buffers, const BlockMoeWeights &weights,
           const MoePlan &plan, const std::function<void(bool)> &gather,
           const std::function<void(uint32_t, const MoeBuffers &)> &passes);

private:
  struct Impl;
  explicit HotExperts(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};
} // namespace splash::ops
