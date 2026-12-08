#include "ops/CpuInputProjection.hpp"

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include <bit>
#include <cmath>
#include <stdexcept>

namespace splash::ops {
namespace {
float fromBf16(uint16_t bits) { return std::bit_cast<float>(uint32_t{bits} << 16); }

uint16_t toBf16(float x) {
  const uint32_t bits = std::bit_cast<uint32_t>(x);
  if ((bits & 0x7fffffffU) > 0x7f800000U) return uint16_t((bits >> 16) | 0x40U);
  return uint16_t((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}
} // namespace

bool CpuInputProjection::supports(const Projection &p) noexcept {
  if (!p.inputSize || !p.outputSize || p.inputSize % 64 || p.outputSize % 64 ||
      p.planeInputs() || p.rotation || p.blocks().segments.empty()) return false;
  for (const auto &s : p.blocks().segments) {
    if (s.isFloat() || s.formatId != GGUF_FMT_AF8G64 || !s.plane0.contents() || !s.meta.contents())
      return false;
    const uint64_t tiles = (uint64_t{s.outputSize} + QUANT_TILE_ROWS - 1) / QUANT_TILE_ROWS;
    const uint64_t elements = tiles * QUANT_TILE_ROWS * s.inputSize;
    if (s.plane0.sizeBytes() < elements || s.meta.sizeBytes() < elements / 64 * sizeof(uint32_t)) return false;
  }
  return true;
}

CpuInputProjection CpuInputProjection::prepare(const Projection &p) {
  if (!supports(p)) throw std::invalid_argument("CPU input projection requires shared affine group-64 byte planes");
  CpuInputProjection result;
  result.inputs_ = p.inputSize;
  result.stride_ = p.outputSize;
  const auto &last = p.blocks().segments.back();
  result.columns_ = last.columnOffset + last.outputSize;
  result.weights_.resize(uint64_t{result.columns_} * result.inputs_);
  for (const auto &s : p.blocks().segments) {
    const auto *codes = static_cast<const uint8_t *>(s.plane0.contents());
    const auto *meta = static_cast<const uint32_t *>(s.meta.contents());
    for (uint32_t row = 0; row < s.outputSize; ++row) {
      float *dst = result.weights_.data() + uint64_t{s.columnOffset + row} * s.inputSize;
      for (uint32_t k = 0; k < s.inputSize; k += 32) {
        const uint32_t m = meta[quant_tile_index(row, k / 64, s.inputSize / 64)];
        const float scale = fromBf16(uint16_t(m)), bias = fromBf16(uint16_t(m >> 16));
        const uint8_t *block = codes + 32 * quant_tile_index(row, k / 32, s.inputSize / 32);
        for (uint32_t i = 0; i < 32; ++i)
          dst[k + i] = static_cast<_Float16>(std::fma(float(block[quant_slot(i)]), scale, bias));
      }
    }
  }
  return result;
}

void CpuInputProjection::evaluate(uint32_t rows, std::span<const uint16_t> input, std::span<uint16_t> output,
                                  std::span<float> inputScratch, std::span<float> outputScratch) const {
  const size_t nx = size_t{rows} * inputs_, ny = size_t{rows} * columns_;
  if (!rows || rows > maxRows || input.size() < nx || inputScratch.size() < nx ||
      output.size() < size_t{rows} * stride_ || outputScratch.size() < ny)
    throw std::invalid_argument("CPU input projection row extents");
  for (size_t i = 0; i < nx; ++i) inputScratch[i] = fromBf16(input[i]);
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, columns_, inputs_, 1.0f, inputScratch.data(), inputs_,
              weights_.data(), inputs_, 0.0f, outputScratch.data(), columns_);
  for (uint32_t row = 0; row < rows; ++row) {
    // The columns past the last real segment are GDN padding. The GPU
    // leaves them as they were, even in the last row of an allocation.
    const float *src = outputScratch.data() + size_t{row} * columns_;
    uint16_t *dst = output.data() + size_t{row} * stride_;
    for (uint32_t col = 0; col < columns_; ++col) dst[col] = toBf16(src[col]);
  }
}
bool CpuInputProjection::addSplit(metal::CommandGraph &graph, const Linear &linear, const Projection &p,
                                  const LinearBuffers &b, const LinearPlan &plan, HostRows evaluateTail) {
  const uint32_t rows = plan.workload().rows, tail = CpuInputProjection::share(rows);
  if (!tail || !plan.configuration().mmaPrefill || plan.input() != LinearInput::Plain ||
      plan.destination() != FloatOutput::BFloat16 || b.residual || b.gateScratch ||
      plan.workload().epilogue != LinearEpilogue::None || !b.input.contents() || !b.output.contents()) return false;
  const uint32_t prefix = rows - tail;
  const uint64_t xStride = uint64_t{p.inputSize} * sizeof(uint16_t), yStride = uint64_t{p.outputSize} * sizeof(uint16_t);
  if (b.output.offsetBytes() % 128 || prefix * yStride % 128) return false;
  auto x = b.input.view(prefix * xStride, tail * xStride);
  auto y = b.output.view(prefix * yStride, tail * yStride);
  auto gpu = b;
  gpu.input = b.input.view(0, prefix * xStride);
  gpu.output = b.output.view(0, prefix * yStride);
  const auto gpuPlan = linear.plan(p, prefix, LinearEpilogue::None, nullptr, rows);
  if (gpuPlan.storageRows() != prefix || !gpuPlan.configuration().mmaPrefill) return false;
  // The two agents share read-only weights and consume disjoint input rows.
  // The only buffer visible to both for writing is the output. Its views
  // end/start at a 128-byte boundary; the backend checks every beside binding.
  graph.host([evaluate = std::move(evaluateTail), x, y, tail] { evaluate(tail, x, y); },
             {}, metal::HostStepGpu::Idle, {}, [&] { linear.add(graph, gpu, p, gpuPlan); }, {y});
  return true;
}
} // namespace splash::ops
