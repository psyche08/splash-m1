// Whether the Neural Engine can take the shared expert slice of Qwen4-35B-A3B's MoE blocks (hidden 2048 -> 512 ->
// 2048, SiLU, every row of a prefill chunk: one ninth of a chunk's expert rows, known when the command is encoded)
// off the GPU through ane::Handoff, with no CPU step: a microbenchmark of the question, not an engine path.
//   moe-shared-ane-benchmark <metallib> <model bundle> [--phase load,numeric,scaled,scaled-gate,latency,beside,command,b16|all]
//       [--layers 0,20,39] [--rows 128,384,1024,1715,2048] [--rounds 30] [--command-rounds 7] [--programs 40]
//       [--silu sigmoid|tanh] [--spatial HxW] [--nonce text] [--inputs rows.bf16] [--cache directory]
//       [--compile-budget seconds] [--commit text] [--out result.json]
// The routed experts are synthetic (af4g64, as gguf-moe-benchmark draws them) and the shared expert's gate, up and
// down are a layer's own, read from the bundle's checkpoint (af8g128) and repacked as the tests repack MLX rows, so
// the GPU's tiles and the ANE's constants hold the same half values and the error is the activations' alone.
// - load: one constant-weight fp16 program a layer (1x1 convolutions over 2048 channels, a token per spatial
//   column, HotExperts' program with one group), 2048 tokens wide, all kept loaded: construction times, the first
//   refusal, whether they share one surface pair, each one's output against a CPU reference, unload and load.
// - numeric: the ANE's rows (rounded to bf16 as a join would store them) against the GPU's shared rows of a real
//   step and against a double-precision reference, per layer, SiLU form (sigmoid(g) g, or g/2 (1 + tanh(g/2))) and
//   input set (S1 uniform, S2 unit-RMS Gaussian rows, S3 = S2 / 16, S4 = S2 * 16, S5 a file's rows).
// - scaled: the numeric phase's rows against the reference through a program that takes each token's row over a
//   power of two near its RMS and the scales beside them, with a gain on the up branch: what small rows need.
// - scaled-gate: the per-token scale, gain 2^4, tanh candidate checked against Metal and the double reference.
//   Requires --inputs <directory> with a layer-N.bf16 file for every requested layer. S1–S3 and S5 meet the full
//   numeric limits; S4 must stay finite. The weighted block comparison reuses the synthetic routed block.
// - latency: an evaluation's time on an idle GPU by width, back to back, at a prefill's cadence (one layer-step
//   every 49 ms) on one program and rotating over all loaded, and first after 2 s and 20 s idle.
// - beside: the same beside a GPU running expert passes, the GPU's slowdown, and the shared slice's GPU cost: the
//   expert passes with and without the shared tiles (the tile count rewritten on the CPU).
// - command: commands of 8 layer-steps shaped as an engine split would be (stand-in work, gather, signal, passes
//   without the shared tiles, wait, combine) against the same with the shared tiles and no events, and the parts;
//   the split on eight layers' programs, on every loaded layer's in turn, on a chunk-wide one and on b16's.
// - b16: one program for all layers, fp16 matmuls over weight surfaces, at 2048 tokens.
// --nonce names the programs' functions apart, so each compiles cold again; it keeps the load phase to 4 programs.
// Never under MTL_SHADER_VALIDATION=1: the Neural Engine cannot share an event the validation layer wraps.
#include "../tests/engine/MoeFixture.hpp"
#include "../tests/engine/MoeStep.hpp"
#include "DispatchReplay.hpp"
#include "ane/Handoff.hpp"
#include "ane/Program.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/MoE.h"
#include "model/ExpertStore.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "ops/ExecutionPlans.hpp"
#include "ops/MoE.hpp"

#include <dispatch/dispatch.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace splash;
using metal::ComputeDispatch;
using metal::EventStep;
using metal::MetalBackend;
using ops::BlockMoeWeights;
using ops::MoeBuffers;
using ops::MoePlan;
using ops::MoeShape;
using Clock = AwakeClock;

constexpr uint32_t kHidden = 2048, kMid = 512, kExperts = 256, kTopK = 8, kRoutes = kTopK + 1, kLayers = 40;
// A full prefill chunk's rows, the width of a layer's program, and the rows of a 3763-token prompt's second chunk.
constexpr uint32_t kChunk = 2048, kTail = 1715;
constexpr uint32_t kCommandLayers = 8, kLoadRepeats = 6, kReferenceRows = 256;
// GPU-only prefill of a 3763-token prompt on this M1 Max (moe-ane-prefill.md, D), 80 layer-steps.
constexpr double kPromptMs = 3942.9, kCadenceMs = kPromptMs / 80;

// ---------------------------------------------------------------- output

class Json final {
public:
  Json() : text_("null") {}
  template <class T>
    requires std::is_arithmetic_v<T>
  Json(T value) {
    if constexpr (std::is_same_v<T, bool>) {
      text_ = value ? "true" : "false";
    } else if constexpr (std::is_integral_v<T>) {
      text_ = std::to_string(value);
    } else if (std::isfinite(value)) {
      char text[40];
      std::snprintf(text, sizeof text, "%.9g", double(value));
      text_ = text;
    } else {
      text_ = "null";
    }
  }
  Json(const char *value) : Json(std::string(value)) {}
  Json(const std::string &value) {
    text_ = "\"";
    for (const char c : value) {
      if (c == '"' || c == '\\') text_ += '\\';
      if (static_cast<unsigned char>(c) < 0x20) text_ += ' ';
      else text_ += c;
    }
    text_ += '"';
  }
  Json(const std::vector<Json> &items) {
    text_ = "[";
    for (const Json &item : items) text_ += (text_.size() > 1 ? ", " : "") + item.text_;
    text_ += "]";
  }
  template <class T>
    requires std::is_arithmetic_v<T>
  Json(const std::vector<T> &values) : Json(std::vector<Json>(values.begin(), values.end())) {}
  static Json raw(std::string text) {
    Json json;
    json.text_ = std::move(text);
    return json;
  }
  [[nodiscard]] const std::string &text() const { return text_; }

private:
  std::string text_;
};

struct Object final {
  Object &operator()(const std::string &key, const Json &value) {
    text += (text.empty() ? "" : ", ") + Json(key).text() + ": " + value.text();
    return *this;
  }
  [[nodiscard]] Json json() const { return Json::raw("{" + text + "}"); }
  std::string text;
};

double milliseconds(Clock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); }
double secondsSince(Clock::time_point start) { return milliseconds(Clock::now() - start) / 1e3; }
void sleepUntil(Clock::time_point when) {
  const auto left = when - Clock::now();
  if (left > Clock::duration::zero()) std::this_thread::sleep_for(left);
}

struct Stats final {
  size_t n = 0;
  double median = NAN, p10 = NAN, p90 = NAN, min = NAN, max = NAN;
};
Stats statsOf(std::vector<double> v) {
  Stats s;
  s.n = v.size();
  if (v.empty()) return s;
  std::sort(v.begin(), v.end());
  const auto at = [&](double q) { return v[size_t(q * double(v.size() - 1) + 0.5)]; };
  s.median = v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
  s.p10 = at(0.1);
  s.p90 = at(0.9);
  s.min = v.front();
  s.max = v.back();
  return s;
}
double medianOf(const std::vector<double> &v) { return statsOf(v).median; }
Object &add(Object &o, const Stats &s) {
  return o("n", s.n)("median_ms", s.median)("p10_ms", s.p10)("p90_ms", s.p90)("min_ms", s.min)("max_ms", s.max);
}

float fromBf16(uint16_t x) { return std::bit_cast<float>(uint32_t{x} << 16); }
// Nearest, ties to even: what the engine's hot-expert merge stores (ops/HotExperts.cpp).
uint16_t toBf16(float x) {
  const uint32_t bits = std::bit_cast<uint32_t>(x);
  return uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

std::vector<uint32_t> numbers(const std::string &text) {
  std::vector<uint32_t> values;
  std::stringstream stream(text);
  for (std::string item; std::getline(stream, item, ',');)
    if (!item.empty()) values.push_back(uint32_t(std::stoul(item)));
  return values;
}

struct Options final {
  std::string metallib, bundle, out, nonce, inputs, cache, commit = "unknown", silu = "sigmoid";
  std::vector<uint32_t> layers{0, 20, 39}, rows{128, 384, 1024, kTail, kChunk};
  uint32_t rounds = 30, commandRounds = 7, programs = kLayers, spatialRows = 1;
  double compileBudget = 600, compileLimit = 300;
  std::set<std::string> phases{"load", "numeric", "scaled", "latency", "beside", "command", "b16"};
  [[nodiscard]] bool runs(const char *phase) const { return phases.contains(phase); }
};

// ---------------------------------------------------------------- the shared expert's weights

// A projection of a layer's shared expert: its planes as the load-time repack lays them out, and its values rounded
// through half, row-major [rows][columns]: what the GPU's MMA tile multiplies by (kernels/common/gguf_mma_tile.h)
// and what the ANE's constants hold.
struct Projection final {
  uint32_t rows = 0, columns = 0;
  gguf_reference::Packed planes;
  std::vector<float> values;
};
struct LayerWeights final {
  uint32_t layer = 0;
  Projection gate, up, down;
  std::vector<float> scalarGate;
};

std::vector<uint8_t> tensorBytes(const model::SafetensorsCheckpoint &checkpoint, const std::string &name,
                                 const std::string &dtype, uint64_t rows, uint64_t columns) {
  const model::SourceTensor &tensor = checkpoint.require(name);
  const uint64_t bytes = rows * columns * (dtype == "U32" ? 4 : 2);
  if (tensor.dtype != dtype || tensor.shape != std::vector<uint64_t>{rows, columns} || tensor.bytes != bytes)
    throw std::runtime_error(name + " is not " + dtype + " [" + std::to_string(rows) + ", " + std::to_string(columns) +
                             "]");
  std::vector<uint8_t> data(bytes);
  tensor.read(0, data);
  return data;
}

gguf_reference::Fmt sharedFormat() {
  const gguf_reference::Fmt format = gguf_reference::fmtNamed("af8g128");
  if (format == gguf_reference::FMT_COUNT) throw std::runtime_error("no af8g128 format");
  return format;
}

// MLX affine 8 bits in groups of 128: a row's codes one byte each, bf16 scales and biases per group.
Projection projection(const model::SafetensorsCheckpoint &checkpoint, const std::string &module, uint32_t rows,
                      uint32_t columns, std::vector<float> *exact = nullptr) {
  const auto weight = tensorBytes(checkpoint, module + ".weight", "U32", rows, columns / 4);
  const auto scales = tensorBytes(checkpoint, module + ".scales", "BF16", rows, columns / 128);
  const auto biases = tensorBytes(checkpoint, module + ".biases", "BF16", rows, columns / 128);
  const auto native = gguf_reference::mlxNative(sharedFormat(), rows, columns, weight, scales, biases);
  Projection p;
  p.rows = rows;
  p.columns = columns;
  std::vector<float> values;
  p.planes = gguf_reference::repack(sharedFormat(), native, rows, columns, &values, &p.values);
  if (exact) *exact = std::move(values);
  return p;
}

// Whether af8g128's planes are addressed as an engine decode of them would read them: element k of row n is the
// byte at 32 quant_tile_index(n, k / 32, K / 32) + quant_slot(k % 32) of plane0, and its group's scale and bias the
// low and high halves of the meta word at quant_tile_index(n, k / 128, K / 128).
bool planeFormula(const Projection &p, const std::vector<float> &exact) {
  const uint32_t K = p.columns;
  for (uint32_t n = 0; n < p.rows; ++n)
    for (uint32_t k = 0; k < K; ++k) {
      const uint8_t code = p.planes.w0[32 * quant_tile_index(n, k / 32, K / 32) + quant_slot(k % 32)];
      uint32_t meta;
      std::memcpy(&meta, p.planes.meta.data() + 4 * quant_tile_index(n, k / 128, K / 128), sizeof meta);
      const float value = std::fma(float(code), fromBf16(uint16_t(meta)), fromBf16(uint16_t(meta >> 16)));
      if (std::bit_cast<uint32_t>(value) != std::bit_cast<uint32_t>(exact[size_t(n) * K + k])) return false;
    }
  return true;
}

struct Weights final {
  explicit Weights(const std::filesystem::path &bundle)
      : checkpoint(std::filesystem::exists(bundle / "target") ? bundle / "target" : bundle) {}
  const LayerWeights &layer(uint32_t index) {
    if (const auto found = layers.find(index); found != layers.end()) return found->second;
    const std::string mlp = "language_model.model.layers." + std::to_string(index) + ".mlp.";
    LayerWeights w;
    w.layer = index;
    std::vector<float> exact[3];
    w.gate = projection(checkpoint, mlp + "shared_expert.gate_proj", kMid, kHidden, &exact[0]);
    w.up = projection(checkpoint, mlp + "shared_expert.up_proj", kMid, kHidden, &exact[1]);
    w.down = projection(checkpoint, mlp + "shared_expert.down_proj", kHidden, kMid, &exact[2]);
    if (!index)
      planeFormulaOk = planeFormula(w.gate, exact[0]) && planeFormula(w.up, exact[1]) && planeFormula(w.down, exact[2]);
    // The scalar gate, 8 bits in groups of 64, which the engine holds as F32.
    const auto code = tensorBytes(checkpoint, mlp + "shared_expert_gate.weight", "U32", 1, kHidden / 4);
    const auto scales = tensorBytes(checkpoint, mlp + "shared_expert_gate.scales", "BF16", 1, kHidden / 64);
    const auto biases = tensorBytes(checkpoint, mlp + "shared_expert_gate.biases", "BF16", 1, kHidden / 64);
    const auto half = [](const std::vector<uint8_t> &bytes, uint32_t i) {
      uint16_t bits;
      std::memcpy(&bits, bytes.data() + 2 * i, sizeof bits);
      return fromBf16(bits);
    };
    for (uint32_t k = 0; k < kHidden; ++k)
      w.scalarGate.push_back(std::fma(float(code[k]), half(scales, k / 64), half(biases, k / 64)));
    return layers.emplace(index, std::move(w)).first->second;
  }
  model::SafetensorsCheckpoint checkpoint;
  std::map<uint32_t, LayerWeights> layers;
  std::optional<bool> planeFormulaOk;
};

// ---------------------------------------------------------------- rows

// A set of kChunk rows of bf16 values.
struct InputSet final {
  std::string name;
  std::vector<float> values;
};
std::vector<uint16_t> bitsOf(const std::vector<float> &values) {
  std::vector<uint16_t> bits(values.size());
  for (size_t i = 0; i < values.size(); ++i) bits[i] = toBf16(values[i]);
  return bits;
}
std::vector<InputSet> inputSets(const std::string &file) {
  std::vector<InputSet> sets;
  const size_t count = size_t(kChunk) * kHidden;
  std::mt19937 uniformRng(0x5101);
  std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
  InputSet s1{"S1", std::vector<float>(count)};
  for (float &v : s1.values) v = moe_fixture::bf16(unit(uniformRng));
  // Rows of unit RMS, as a layer's normalized rows are to first order, and the same 16 times smaller and larger
  // (powers of two keep them bf16 values).
  std::mt19937 normalRng(0x5102);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  InputSet s2{"S2", std::vector<float>(count)}, s3{"S3", std::vector<float>(count)}, s4{"S4", std::vector<float>(count)};
  for (uint32_t r = 0; r < kChunk; ++r) {
    float *row = s2.values.data() + size_t(r) * kHidden;
    double square = 0;
    for (uint32_t c = 0; c < kHidden; ++c) square += double(row[c] = normal(normalRng)) * row[c];
    const float scale = float(1.0 / std::sqrt(square / kHidden));
    for (uint32_t c = 0; c < kHidden; ++c) row[c] = moe_fixture::bf16(row[c] * scale);
  }
  for (size_t i = 0; i < count; ++i) {
    s3.values[i] = s2.values[i] / 16;
    s4.values[i] = s2.values[i] * 16;
  }
  sets = {std::move(s1), std::move(s2), std::move(s3), std::move(s4)};
  if (!file.empty()) {
    // Raw little-endian bf16 rows of kHidden values, repeated to fill the chunk.
    std::ifstream stream(file, std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
    const size_t rows = bytes.size() / (2 * kHidden);
    if (!rows || bytes.size() % (2 * kHidden))
      throw std::runtime_error(file + " does not hold whole rows of " + std::to_string(kHidden) + " bf16 values");
    InputSet s5{"S5", std::vector<float>(count)};
    for (size_t i = 0; i < count; ++i) {
      uint16_t bits;
      std::memcpy(&bits, bytes.data() + 2 * (i % (rows * kHidden)), sizeof bits);
      s5.values[i] = fromBf16(bits);
    }
    sets.push_back(std::move(s5));
  }
  return sets;
}

// Rows whose routes are drawn at random over all experts, as gguf-moe-benchmark's: the timing phases' chunks.
std::vector<float> routedRows(uint32_t rows, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
  std::vector<float> x(size_t(rows) * kHidden);
  std::vector<uint32_t> experts(kExperts);
  for (uint32_t e = 0; e < kExperts; ++e) experts[e] = e;
  for (uint32_t r = 0; r < rows; ++r) {
    std::shuffle(experts.begin(), experts.end(), rng);
    for (uint32_t k = 0; k < kHidden; ++k)
      x[size_t(r) * kHidden + k] = moe_fixture::bf16(k < kExperts ? 0.05f * unit(rng) : unit(rng));
    for (uint32_t rank = 0; rank < kTopK; ++rank)
      x[size_t(r) * kHidden + experts[rank]] = moe_fixture::bf16(1.0f - 0.05f * rank);
  }
  return x;
}

// ---------------------------------------------------------------- the CPU reference

// Rows `rows` of `input` through a layer's shared expert in double: weights as both devices hold them, an exact
// SiLU, no rounding between the steps; and the largest magnitudes on the way.
struct Reference final {
  std::vector<uint32_t> rows;
  std::vector<double> y;   // [rows.size()][kHidden]
  double maxX = 0, maxG = 0, maxU = 0, maxH = 0, maxY = 0;
};
double dot(const float *w, const double *x, uint32_t n) {
  double a = 0, b = 0, c = 0, d = 0;
  for (uint32_t k = 0; k < n; k += 4) {
    a += double(w[k]) * x[k];
    b += double(w[k + 1]) * x[k + 1];
    c += double(w[k + 2]) * x[k + 2];
    d += double(w[k + 3]) * x[k + 3];
  }
  return (a + b) + (c + d);
}
Reference reference(const LayerWeights &w, const std::vector<float> &input, std::vector<uint32_t> rows) {
  Reference result;
  result.rows = std::move(rows);
  const size_t count = result.rows.size();
  result.y.resize(count * kHidden);
  std::vector<std::array<double, 5>> peaks(count);
  const Reference *self = &result;
  double *y = result.y.data();
  auto *peak = peaks.data();
  const LayerWeights *weights = &w;
  const float *x32 = input.data();
  dispatch_apply(count, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
    std::vector<double> x(kHidden), h(kMid);
    std::array<double, 5> m{};
    const float *row = x32 + size_t(self->rows[i]) * kHidden;
    for (uint32_t k = 0; k < kHidden; ++k) m[0] = std::max(m[0], std::abs(x[k] = row[k]));
    for (uint32_t j = 0; j < kMid; ++j) {
      const double g = dot(weights->gate.values.data() + size_t(j) * kHidden, x.data(), kHidden);
      const double u = dot(weights->up.values.data() + size_t(j) * kHidden, x.data(), kHidden);
      h[j] = u * g / (1.0 + std::exp(-g));
      m[1] = std::max(m[1], std::abs(g));
      m[2] = std::max(m[2], std::abs(u));
      m[3] = std::max(m[3], std::abs(h[j]));
    }
    for (uint32_t c = 0; c < kHidden; ++c) {
      const double value = dot(weights->down.values.data() + size_t(c) * kMid, h.data(), kMid);
      y[i * kHidden + c] = value;
      m[4] = std::max(m[4], std::abs(value));
    }
    peak[i] = m;
  });
  for (const auto &m : peaks) {
    result.maxX = std::max(result.maxX, m[0]);
    result.maxG = std::max(result.maxG, m[1]);
    result.maxU = std::max(result.maxU, m[2]);
    result.maxH = std::max(result.maxH, m[3]);
    result.maxY = std::max(result.maxY, m[4]);
  }
  return result;
}
std::vector<uint32_t> spacedRows(uint32_t count, uint32_t of = kChunk) {
  std::vector<uint32_t> rows;
  for (uint32_t i = 0; i < count; ++i) rows.push_back(i * (of / count));
  return rows;
}

// ---------------------------------------------------------------- ANE programs

// A program's input and output: surfaces of kHidden rows, one a channel, of `width` fp16 tokens each, the layout an
// engine pack and join would write and read (channel-major, rows padded to 64 bytes).
struct Surfaces final {
  ane::Surface input, output;
  uint32_t width = 0;
};
Surfaces makeSurfaces(MetalBackend &backend, uint32_t width) {
  Surfaces s{ane::Surface::create(backend, kHidden, width, ane::Surface::Element::Float16),
             ane::Surface::create(backend, kHidden, width, ane::Surface::Element::Float16), width};
  std::memset(s.input.buffer.contents(), 0, s.input.buffer.sizeBytes());
  std::memset(s.output.buffer.contents(), 0, s.output.buffer.sizeBytes());
  return s;
}
// Tokens [0, rows) of the input from bf16 rows, the rest of the width zero; and the output's as bf16 bits, with the
// count of values that are not finite. Both in milliseconds: the scalar conversions an engine path must not run.
double fill(const Surfaces &s, const std::vector<uint16_t> &bits, uint32_t rows) {
  const auto begun = Clock::now();
  auto *x = static_cast<_Float16 *>(s.input.buffer.contents());
  const size_t stride = s.input.strideBytes / sizeof(*x);
  for (uint32_t c = 0; c < kHidden; ++c) {
    _Float16 *row = x + c * stride;
    for (uint32_t r = 0; r < rows; ++r) row[r] = _Float16(fromBf16(bits[size_t(r) * kHidden + c]));
    std::fill(row + rows, row + s.width, _Float16(0));
  }
  return milliseconds(Clock::now() - begun);
}
struct Output final {
  std::vector<float> rounded, raw;   // [rows][kHidden]: as bf16 values, and as the ANE wrote them
  uint64_t nonfinite = 0;
  double ms = 0;
};
Output read(const Surfaces &s, uint32_t rows) {
  Output out;
  out.rounded.resize(size_t(rows) * kHidden);
  out.raw.resize(size_t(rows) * kHidden);
  const auto begun = Clock::now();
  const auto *y = static_cast<const _Float16 *>(s.output.buffer.contents());
  const size_t stride = s.output.strideBytes / sizeof(*y);
  for (uint32_t c = 0; c < kHidden; ++c)
    for (uint32_t r = 0; r < rows; ++r) {
      const float value = float(y[c * stride + r]);
      out.nonfinite += !std::isfinite(value);
      out.raw[size_t(r) * kHidden + c] = value;
      out.rounded[size_t(r) * kHidden + c] = fromBf16(toBf16(value));
    }
  out.ms = milliseconds(Clock::now() - begun);
  return out;
}

struct Source final {
  std::string mil, function;
  std::vector<uint8_t> blob;
};
std::string tensor4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  return "tensor<fp16, [" + std::to_string(a) + ", " + std::to_string(b) + ", " + std::to_string(c) + ", " +
         std::to_string(d) + "]>";
}
// SiLU of `g` times `u` over `type`: through the ANE's sigmoid as the hot experts' program has it, or as
// g/2 (1 + tanh(g/2)), the dense split's form (ops/AneFfn.cpp).
std::string swiglu(const std::string &type, bool tanh) {
  std::ostringstream mil;
  if (tanh)
    mil << type << " gh = mul(x = g, y = fp16(0x1p-1));\n"
        << type << " th = tanh(x = gh);\n"
        << type << " tp = add(x = th, y = fp16(0x1p+0));\n"
        << type << " silu = mul(x = gh, y = tp);\n";
  else
    mil << type << " sig = sigmoid(x = g);\n" << type << " silu = mul(x = g, y = sig);\n";
  mil << type << " gu = mul(x = silu, y = u);\n";
  return mil.str();
}

// Option A: ops/HotExperts.cpp's program of one group, a layer's shared expert as fp16 constants, `width` tokens as
// spatialRows x (width / spatialRows) spatial elements; `nonce` in the function's name changes the service's key.
Source convSource(const LayerWeights &w, const Surfaces &s, uint32_t spatialRows, bool tanh, const std::string &nonce) {
  const uint32_t width = s.width, sh = spatialRows, sw = width / spatialRows;
  if (!sh || sh * sw != width) throw std::invalid_argument("the spatial rows do not divide the width");
  Source source;
  source.function = "shared" + nonce;
  source.blob.assign(64, 0);
  source.blob[0] = 3;
  source.blob[4] = 2;
  const auto dims = [](uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    return "tensor<int32, [4]>([" + std::to_string(a) + ", " + std::to_string(b) + ", " + std::to_string(c) + ", " +
           std::to_string(d) + "])";
  };
  const std::string flat = tensor4(1, 1, kHidden, width), mid = tensor4(1, kMid, sh, sw);
  std::ostringstream mil;
  mil << "program(1.3)\n{\nfunc " << source.function << "<ios18>(" << s.input.bufferType(kHidden, width) << " x) {\n"
      << flat << " xt = tensor_buffer_to_tensor<ios17>(input = x);\n"
      << tensor4(1, kHidden, sh, sw) << " x4 = reshape(x = xt, shape = " << dims(1, kHidden, sh, sw) << ");\n";
  const auto conv = [&](const std::string &name, const std::string &from, const Projection &p) {
    const size_t start = (source.blob.size() + 63) & ~size_t(63);
    source.blob.resize(start);
    const std::vector<_Float16> weights(p.values.begin(), p.values.end());
    const auto record = ane::constantBlob(weights);
    source.blob.insert(source.blob.end(), record.begin() + ane::kConstantOffset, record.end());
    const uint64_t data = start + 64;
    std::memcpy(source.blob.data() + start + 16, &data, sizeof data);
    const std::string type = tensor4(p.rows, p.columns, 1, 1);
    mil << type << " w" << name << " = const()[name = string(\"w" << name << "\"), val = " << type
        << "(BLOBFILE(path = string(\"@model_path/weights.bin\"), offset = uint64(" << start << ")))];\n"
        << tensor4(1, p.rows, sh, sw) << " " << name << " = conv(dilations = tensor<int32, [2]>([1,1]), "
        << "groups = int32(1), pad = tensor<int32, [4]>([0,0,0,0]), pad_type = string(\"valid\"), "
        << "strides = tensor<int32, [2]>([1,1]), weight = w" << name << ", x = " << from << ");\n";
  };
  conv("g", "x4", w.gate);
  conv("u", "x4", w.up);
  mil << swiglu(mid, tanh);
  conv("d", "gu", w.down);
  mil << flat << " y = reshape(x = d, shape = " << dims(1, 1, kHidden, width) << ");\n"
      << s.output.bufferType(kHidden, width) << " out = tensor_to_tensor_buffer<ios17>(input = y, "
      << "interleave_factors = tensor<uint8, [4]>([1,1,1,1]), strides = tensor<int64, [4]>("
      << s.output.strides(kHidden) << "));\n} -> (out);\n}\n";
  source.mil = mil.str();
  return source;
}

// Option A with each token's scale carried beside its rows, as the dense split carries its tokens' (ops/AneFfn.cpp):
// x holds each token's row over its scale and tx the scales; gate's sums times the scale are the true gate values,
// up's stay scaled, times 2^gain, and so do down's, which the reader multiplies back in fp32. Small rows then keep
// their intermediates clear of fp16's floor and large ones clear of its ceiling.
Source scaledSource(const LayerWeights &w, const Surfaces &s, const ane::Surface &scales, bool tanh, uint32_t gain) {
  const uint32_t width = s.width;
  Source source = convSource(w, s, 1, tanh, "scaled" + std::to_string(gain));
  const auto swap = [&](const std::string &from, const std::string &to) {
    const size_t at = source.mil.find(from);
    if (at == std::string::npos) throw std::logic_error("the scaled program's source lacks " + from);
    source.mil.replace(at, from.size(), to);
  };
  const std::string mid = tensor4(1, kMid, 1, width);
  swap(" x) {\n", " x, " + scales.bufferType(1, width) + " tx) {\n" + tensor4(1, 1, 1, width) +
                      " tx_t = tensor_buffer_to_tensor<ios17>(input = tx);\n");
  swap(mid + " g = conv(", mid + " g0 = conv(");
  swap(mid + " u = conv(", mid + " u0 = conv(");
  swap(swiglu(mid, tanh), mid + " g = mul(x = g0, y = tx_t);\n" + mid + " u = mul(x = u0, y = fp16(0x1p+" +
                              std::to_string(gain) + "));\n" + swiglu(mid, tanh));
  return source;
}

// Option B16: one program for every layer, the weights fp16 surfaces a layer-step would restage, as matmuls spelled
// as the dense split spells them (ops/AneFfn.cpp).
struct WeightSurfaces final {
  ane::Surface gate, up, down;
};
WeightSurfaces makeWeightSurfaces(MetalBackend &backend, const LayerWeights &w) {
  const auto staged = [&](const Projection &p) {
    ane::Surface s = ane::Surface::create(backend, p.rows, p.columns, ane::Surface::Element::Float16);
    auto *values = static_cast<_Float16 *>(s.buffer.contents());
    const size_t stride = s.strideBytes / sizeof(*values);
    for (uint32_t n = 0; n < p.rows; ++n)
      for (uint32_t k = 0; k < p.columns; ++k) values[n * stride + k] = _Float16(p.values[size_t(n) * p.columns + k]);
    return s;
  };
  return {staged(w.gate), staged(w.up), staged(w.down)};
}
Source matmulSource(const Surfaces &s, const WeightSurfaces &w, bool tanh, const std::string &nonce) {
  const uint32_t width = s.width;
  Source source;
  source.function = "shared16" + nonce;
  const std::string flat = tensor4(1, 1, kHidden, width), mid = tensor4(1, 1, kMid, width);
  const auto matmul = [](const std::string &weights, const std::string &values) {
    return "matmul(transpose_x = bool(false), transpose_y = bool(false), x = " + weights + "_t, y = " + values + ");\n";
  };
  std::ostringstream mil;
  mil << "program(1.3)\n{\nfunc " << source.function << "<ios18>(" << s.input.bufferType(kHidden, width) << " x, "
      << w.gate.bufferType(kMid, kHidden) << " wg, " << w.up.bufferType(kMid, kHidden) << " wu, "
      << w.down.bufferType(kHidden, kMid) << " wd) {\n"
      << flat << " x_t = tensor_buffer_to_tensor<ios17>(input = x);\n"
      << tensor4(1, 1, kMid, kHidden) << " wg_t = tensor_buffer_to_tensor<ios17>(input = wg);\n"
      << tensor4(1, 1, kMid, kHidden) << " wu_t = tensor_buffer_to_tensor<ios17>(input = wu);\n"
      << tensor4(1, 1, kHidden, kMid) << " wd_t = tensor_buffer_to_tensor<ios17>(input = wd);\n"
      << mid << " g = " << matmul("wg", "x_t") << mid << " u = " << matmul("wu", "x_t") << swiglu(mid, tanh) << flat
      << " d = " << matmul("wd", "gu") << s.output.bufferType(kHidden, width)
      << " out = tensor_to_tensor_buffer<ios17>(input = d, interleave_factors = tensor<uint8, [4]>([1,1,1,1]), "
      << "strides = tensor<int64, [4]>(" << s.output.strides(kHidden) << "));\n} -> (out);\n}\n";
  source.mil = mil.str();
  return source;
}

struct Loaded final {
  uint32_t layer = 0, width = 0;
  bool tanh = false;
  Surfaces surfaces;
  std::unique_ptr<ane::Program> program;
  std::optional<ane::Program::Binding> binding;
  double constructSeconds = 0;
};

// One evaluation: from just before the event reaches its wait to the service's report, and from the report to the
// waiting thread running again.
struct Evaluation final {
  bool ok = false;
  double ms = NAN, wakeMs = NAN;
  Clock::time_point done{};
};
class Agent final {
public:
  explicit Agent(MetalBackend &backend) : event_(backend.newSharedEvent()) {}
  Evaluation run(Loaded &p) {
    struct Report final {
      std::promise<bool> result;
      Clock::time_point at{};
    };
    auto report = std::make_shared<Report>();
    auto future = report->result.get_future();
    const uint64_t wait = ++serial_, signal = ++serial_;
    const auto begun = Clock::now();
    event_.signal(wait);
    p.program->enqueue(*p.binding, event_, wait, signal, [report](bool ok) {
      report->at = Clock::now();
      report->result.set_value(ok);
    });
    if (future.wait_for(std::chrono::seconds(5)) != std::future_status::ready) return {};
    const bool ok = future.get();
    const auto woken = Clock::now();
    return {ok, milliseconds(report->at - begun), milliseconds(woken - report->at), report->at};
  }

private:
  metal::SharedEvent event_;
  uint64_t serial_ = 0;
};

// ---------------------------------------------------------------- the GPU's step

struct Gpu final {
  Gpu(MetalBackend &backend, const LayerWeights &w)
      : backend(backend), shape{.hiddenSize = kHidden, .experts = kExperts, .expertsPerToken = kTopK,
                                .expertIntermediateSize = kMid},
        plans(backend.capabilities(), ops::Int8Activations::Off) {
    // gguf-moe-benchmark's block: a router whose expert e scores 4 x[e], routed experts of random af4g64 weights at
    // a model's magnitudes, unit scales. The shared expert and its scalar gate are layer `w`'s.
    std::mt19937 rng(9);
    const gguf_reference::Fmt routedFormat = gguf_reference::fmtNamed("af4g64");
    const auto planes = [&](uint32_t rows, uint32_t k) {
      const std::vector<uint8_t> native = gguf_reference::makeNative(routedFormat, rows, k, rng);
      return moe_fixture::planeSegment(backend, routedFormat, gguf_reference::repack(routedFormat, native, rows, k, nullptr),
                                       rows, k);
    };
    std::vector<float> router(size_t(kExperts) * kHidden, 0.0f);
    for (uint32_t e = 0; e < kExperts; ++e) router[size_t(e) * kHidden + e] = 4.0f;
    const std::vector<float> scales(3 * kExperts, 1.0f);
    block.router = moe_fixture::floatSegment(backend, router, kExperts, kHidden);
    block.gate.routed = planes(kExperts * kMid, kHidden);
    block.up.routed = planes(kExperts * kMid, kHidden);
    block.down.routed = planes(kExperts * kHidden, kMid);
    block.expertScales = moe_fixture::upload(backend, scales.data(), scales.size() * sizeof(float), "moe-expert-scales");
    block.slotTable = model::residentExpertSlots(backend, kExperts);
    block.slots = kExperts;
    block = of(w);
    block.chunks = ops::residentExpertChunks(block);
    const std::array<const BlockMoeWeights *, 1> blocks{&block};
    routerFormat = ops::moeRouterFormat(blocks);
  }
  // The block with layer `w`'s shared expert.
  [[nodiscard]] BlockMoeWeights of(const LayerWeights &w) const {
    BlockMoeWeights b = block;
    const auto segment = [&](const Projection &p) {
      return moe_fixture::planeSegment(backend, sharedFormat(), p.planes, p.rows, p.columns);
    };
    b.sharedScalarGate = moe_fixture::floatSegment(backend, w.scalarGate, 1, kHidden);
    b.gate.shared = segment(w.gate);
    b.up.shared = segment(w.up);
    b.down.shared = segment(w.down);
    return b;
  }
  [[nodiscard]] MoePlan plan(uint32_t rows) const {
    return plans.moe(shape, routerFormat, rows, ops::StepKind::Prefill);
  }

  MetalBackend &backend;
  MoeShape shape;
  ops::ExecutionPlans plans;
  BlockMoeWeights block;
  uint32_t routerFormat = 0;
};

// One MoE step on buffers of its own: its graph, which its replays point into, and once it ran, its gather, expert
// passes and combine, and the tile count its grouping wrote.
struct Step final {
  Step(Gpu &gpu, uint32_t rows) : gpu(gpu), plan(gpu.plan(rows)), rows(rows) {
    const uint64_t bytes = uint64_t{rows} * kHidden * 2;
    buffers.input = moe_fixture::zeros(gpu.backend, uint64_t{plan.inputRows()} * kHidden * 2, "input");
    buffers.residual = moe_fixture::zeros(gpu.backend, bytes, "residual");
    buffers.output = moe_fixture::zeros(gpu.backend, bytes, "output");
    const auto &workspace = plan.workspace();
    for (const ops::MoeScratchField &field : ops::kMoeScratchFields)
      buffers.scratch.*field.buffer = moe_fixture::zeros(gpu.backend, workspace.*field.bytes, "moe-scratch");
  }
  void set(const std::vector<float> &input, const std::vector<float> &residual) {
    const auto write = [&](const metal::MetalBuffer &buffer, const std::vector<float> &values) {
      const std::vector<uint16_t> bits = bitsOf(values);
      std::memcpy(buffer.contents(), bits.data(), size_t(rows) * kHidden * 2);
    };
    write(buffers.input, input);
    write(buffers.residual, residual);
  }
  // Encodes the step with `block` and runs it; then its parts are its replays.
  void run(const BlockMoeWeights &block) {
    gather.clear();
    passes.clear();
    combine.clear();
    kernels.clear();
    graph = metal::CommandGraph();
    test::addMoeStep(graph, buffers, block, plan);
    static_cast<void>(gpu.backend.submitCommandAsync(graph.command()).wait());
    for (const ComputeDispatch &dispatch : graph.dispatches()) {
      kernels.push_back(dispatch.pipelineName);
      if (dispatch.pipelineName.rfind("moe_gather", 0) == 0) gather.push_back(dispatch);
      if (dispatch.pipelineName.rfind("moe_expert_", 0) == 0) passes.push_back(dispatch);
      if (dispatch.pipelineName.rfind("moe_combine", 0) == 0) combine.push_back(dispatch);
    }
    full = *count();
    // The shared slice's tiles are the last ceil(rows / tile rows) and the grids' second entry is the tile count:
    // what dropping them from the passes relies on.
    sharedTiles = (rows + plan.tileRows() - 1) / plan.tileRows();
    const auto *tiles = static_cast<const MoeTileDescriptor *>(buffers.scratch.tileDescriptors.contents());
    tilesError.clear();
    if (full.gate_up_grid[1] != full.tiles || full.down_grid[1] != full.tiles)
      tilesError = "a pass grid's second entry is not the tile count";
    else if (full.tiles < sharedTiles || full.tiles > plan.maximumTiles())
      tilesError = "the tile count is out of range";
    else
      for (uint32_t t = 0; t < full.tiles && tilesError.empty(); ++t)
        if ((tiles[t].expert >= kExperts) != (t >= full.tiles - sharedTiles))
          tilesError = "the shared slice's tiles are not the last";
  }
  [[nodiscard]] MoeTileCount *count() const {
    return static_cast<MoeTileCount *>(buffers.scratch.tileCount.contents());
  }
  // The passes' tiles with or without the shared slice's, while no command runs.
  void shared(bool present) const {
    if (!tilesError.empty()) throw std::runtime_error(tilesError);
    MoeTileCount *live = count();
    *live = full;
    if (present) return;
    live->tiles -= sharedTiles;
    live->gate_up_grid[1] = live->down_grid[1] = live->tiles;
  }

  Gpu &gpu;
  MoePlan plan;
  uint32_t rows;
  MoeBuffers buffers;
  metal::CommandGraph graph;
  std::vector<ComputeDispatch> gather, passes, combine;
  std::vector<std::string> kernels;
  MoeTileCount full{};
  uint32_t sharedTiles = 0;
  std::string tilesError;
};

void append(std::vector<ComputeDispatch> &to, const std::vector<ComputeDispatch> &from, uint32_t times = 1) {
  for (uint32_t i = 0; i < times; ++i) to.insert(to.end(), from.begin(), from.end());
}

// ---------------------------------------------------------------- the run

struct Run final {
  Run(const Options &options, MetalBackend &backend)
      : options(options), backend(backend), weights(options.bundle), agent(backend),
        limits{std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(options.compileLimit)),
               [] { return false; }} {}

  // A layer's program of `width` tokens over `surfaces`; throws what the service refuses.
  Loaded conv(uint32_t layer, const Surfaces &surfaces, bool tanh, const std::string &nonce = {}) {
    const uint32_t spatial = surfaces.width % spatialRows ? 1 : spatialRows;
    const Source source = convSource(weights.layer(layer), surfaces, spatial, tanh, nonce);
    Loaded loaded{layer, surfaces.width, tanh, surfaces, nullptr, std::nullopt, 0};
    const auto begun = Clock::now();
    loaded.program = std::make_unique<ane::Program>(source.mil, source.blob, limits, options.cache);
    loaded.constructSeconds = secondsSince(begun);
    loaded.binding.emplace(loaded.program->bind(loaded.program->procedure(source.function),
                                                std::span(&loaded.surfaces.input, 1), loaded.surfaces.output));
    return loaded;
  }
  // Layer 0's program of `rows` tokens on surfaces of its width, the full width's the first of the layers'; if the
  // service takes no function of that width, of the next multiple of 64. None if it takes neither.
  Loaded *widthProgram(uint32_t rows) {
    if (rows == kChunk && !layers.empty()) return &layers.front();
    if (const auto found = widths.find(rows); found != widths.end()) return &found->second;
    for (const uint32_t width : std::set<uint32_t>{rows, (rows + 63) / 64 * 64}) {
      try {
        Loaded loaded = conv(0, makeSurfaces(backend, width), options.silu == "tanh");
        std::printf("  layer 0 at %u tokens: constructed in %.2f s\n", width, loaded.constructSeconds);
        return &widths.emplace(rows, std::move(loaded)).first->second;
      } catch (const std::exception &failure) {
        problem("a program of " + std::to_string(width) + " tokens: " + failure.what());
      }
    }
    return nullptr;
  }
  // Evaluations of `program` as `next` paces them, after `warm` unrecorded ones.
  template <class Next> std::pair<Stats, Stats> sample(uint32_t count, uint32_t warm, Next &&next, std::vector<double> *kept = nullptr) {
    std::vector<double> ms, wake;
    for (uint32_t i = 0; i < count + warm; ++i) {
      const Evaluation e = agent.run(next(i));
      if (!e.ok) throw std::runtime_error("an ANE evaluation failed or did not report within 5 s");
      if (i < warm) continue;
      ms.push_back(e.ms);
      wake.push_back(e.wakeMs);
    }
    if (kept) *kept = ms;
    return {statsOf(ms), statsOf(wake)};
  }
  void problem(const std::string &text) {
    std::printf("PROBLEM: %s\n", text.c_str());
    problems.push_back(Json(text));
  }
  Gpu &gpu() {
    if (!gpu_) {
      const auto begun = Clock::now();
      gpu_ = std::make_unique<Gpu>(backend, weights.layer(0));
      std::printf("GPU block (synthetic routed experts, layer 0's shared expert) in %.1f s\n", secondsSince(begun));
    }
    return *gpu_;
  }
  // A step of `rows` routed rows that ran once with layer 0's shared expert.
  Step &step(const std::string &name, uint32_t rows, uint32_t seed) {
    auto &slot = steps[name + std::to_string(rows)];
    if (!slot) {
      slot = std::make_unique<Step>(gpu(), rows);
      const std::vector<float> x = routedRows(rows, seed);
      slot->set(x, x);
      slot->run(gpu().block);
      if (!slot->tilesError.empty()) problem("tiles of " + std::to_string(rows) + " rows: " + slot->tilesError);
    }
    return *slot;
  }

  void load();
  void numeric();
  void scaled(bool gate = false);
  bool scaledGatePassed = false;
  void latency();
  void beside();
  void command();
  void b16Load();
  Json commandRows(uint32_t rows);

  const Options &options;
  MetalBackend &backend;
  Weights weights;
  Agent agent;
  ane::Program::Limits limits;
  uint32_t spatialRows = 1;
  std::unique_ptr<Gpu> gpu_;
  std::map<std::string, std::unique_ptr<Step>> steps;
  // A layer's program at index layer, kChunk tokens wide, in the run's SiLU form.
  std::vector<Loaded> layers;
  Surfaces sharedSurfaces;
  bool sharedSurfacesOk = true;
  // Layer 0's program by width, each on surfaces of its width (the full width's is layers[0]).
  std::map<uint32_t, Loaded> widths;
  std::optional<Loaded> b16;
  std::optional<WeightSurfaces> b16Weights;
  std::map<uint32_t, double> idleMedian, besideMedian, besideP90, windowMs, sharedSliceMs;
  double rotatingMedian = NAN, b16IdleMedian = NAN;
  // By split variant and chunk rows: the net saving a layer-step, its least and most by round, and whether every
  // round saved.
  std::map<std::string, std::map<uint32_t, std::array<double, 4>>> netSaving;
  Object result;
  std::vector<Json> problems;
  Object verdict;
};

// Phase 1: a program a layer, all kept loaded.
void Run::load() {
  const bool tanh = options.silu == "tanh";
  const uint32_t target = options.nonce.empty() ? options.programs : std::min(options.programs, 4u);
  std::vector<Json> programs, checkpoints;
  std::string stopped, sharedRefusal;
  uint32_t cap = target;
  double total = 0;
  const auto phaseBegun = Clock::now();
  sharedSurfaces = makeSurfaces(backend, kChunk);
  const std::vector<InputSet> sets = inputSets({});
  const std::vector<float> &probe = sets[1].values;
  const std::vector<uint16_t> probeBits = bitsOf(probe);
  fill(sharedSurfaces, probeBits, kChunk);
  const auto ownSurfaces = [&] {
    Surfaces own = makeSurfaces(backend, kChunk);
    fill(own, probeBits, kChunk);
    return own;
  };
  // Every program on a surface pair of its own, where the service refuses them one pair.
  const auto rebind = [&] {
    for (Loaded &p : layers) {
      p.surfaces = ownSurfaces();
      p.binding.emplace(p.program->bind(p.program->procedure("shared" + options.nonce),
                                        std::span(&p.surfaces.input, 1), p.surfaces.output));
    }
  };
  const auto evaluates = [&](Loaded &p, std::string &error) {
    try {
      const Evaluation e = agent.run(p);
      if (e.ok) return e.ms;
      error = "an evaluation failed or did not report";
    } catch (const std::exception &failure) {
      error = failure.what();
    }
    return double(NAN);
  };
  for (const uint32_t goal : {1u, 2u, 4u, 8u, 16u, 24u, 32u, 40u}) {
    const uint32_t count = std::min({goal, cap, target});
    while (layers.size() < count && stopped.empty()) {
      const auto layer = static_cast<uint32_t>(layers.size());
      Object record;
      record("layer", layer);
      // The first program also settles the layout: 1 x width, else the spatial splits of the same memory.
      std::vector<uint32_t> spatials{spatialRows};
      if (!layer)
        for (const uint32_t other : {2u, 4u})
          if (other != spatialRows) spatials.push_back(other);
      std::string error;
      for (const uint32_t spatial : spatials) {
        spatialRows = spatial;
        for (const bool own : {false, true}) {
          // A refusal of the second program on may be of the shared pair: once more on a pair of its own.
          if (own && (!layer || !sharedSurfacesOk || error.empty())) break;
          try {
            layers.push_back(conv(layer, own || !sharedSurfacesOk ? ownSurfaces() : sharedSurfaces, tanh, options.nonce));
            if (own) {
              sharedSurfacesOk = false;
              sharedRefusal = error;
              rebind();
            }
            error.clear();
          } catch (const ane::Refused &refused) {
            error = std::string("refused: ") + refused.what();
          } catch (const std::exception &failure) {
            error = failure.what();
          }
        }
        if (error.empty()) break;
        std::printf("  layer %u, %ux%u: %s\n", layer, spatial, kChunk / spatial, error.c_str());
      }
      if (!error.empty()) {
        stopped = "layer " + std::to_string(layer) + ": " + error;
        programs.push_back(record("ok", false)("error", error).json());
        break;
      }
      const double seconds = layers.back().constructSeconds;
      total += seconds;
      programs.push_back(record("construct_s", seconds)("ok", true).json());
      std::printf("  layer %2u: constructed in %.2f s (%.1f s in all)\n", layer, seconds, total);
      // Cold compiles past the budget stop at eight programs.
      if (!layer && (seconds > 30 || seconds * target > options.compileBudget) && cap > 8) {
        cap = 8;
        std::printf("  capped at 8 programs: the first took %.1f s\n", seconds);
        result("load_capped_at", cap);
      }
    }
    if (layers.empty()) break;
    if (layers.size() == count || !stopped.empty()) {
      // The newest program, and at two both, still evaluate with this many loaded.
      Object point;
      point("loaded", layers.size());
      std::string error;
      double ms = evaluates(layers.back(), error);
      if (error.empty() && layers.size() == 2) evaluates(layers.front(), error);
      if (!error.empty() && sharedSurfacesOk && layers.size() >= 2) {
        sharedRefusal = error;
        error.clear();
        try {
          rebind();
          sharedSurfacesOk = false;
          ms = evaluates(layers.back(), error);
        } catch (const std::exception &failure) {
          error = failure.what();
        }
      }
      point("ok", error.empty())("ms", ms)("error", error);
      if (!error.empty() && stopped.empty())
        stopped = "an evaluation with " + std::to_string(layers.size()) + " programs loaded: " + error;
      checkpoints.push_back(point.json());
    }
    if (!stopped.empty() || layers.size() >= std::min(cap, target)) break;
  }
  const double phaseSeconds = secondsSince(phaseBegun);
  // Each program's output on the unit-RMS rows against the reference, 16 rows of it.
  bool allOk = !layers.empty();
  std::vector<double> errors;
  const std::vector<uint32_t> rows = spacedRows(16);
  for (Loaded &p : layers) {
    double error = NAN;
    try {
      const Evaluation e = agent.run(p);
      if (e.ok) {
        const Reference ref = reference(weights.layer(p.layer), probe, rows);
        const auto *y = static_cast<const _Float16 *>(p.surfaces.output.buffer.contents());
        const size_t stride = p.surfaces.output.strideBytes / sizeof(*y);
        double difference = 0, norm = 0;
        for (size_t i = 0; i < rows.size(); ++i)
          for (uint32_t c = 0; c < kHidden; ++c) {
            const double value = ref.y[i * kHidden + c];
            difference += std::pow(double(y[c * stride + rows[i]]) - value, 2);
            norm += value * value;
          }
        error = std::sqrt(difference / norm);
      }
    } catch (const std::exception &failure) {
      problem("layer " + std::to_string(p.layer) + " evaluation: " + failure.what());
    }
    errors.push_back(error);
    allOk = allOk && error < 0.01;
  }
  // Unload and load three of them: the first, the middle and the last.
  std::vector<double> unloadMs, loadMs;
  if (!layers.empty())
    for (const size_t index : std::set<size_t>{0, layers.size() / 2, layers.size() - 1}) {
      try {
        auto begun = Clock::now();
        layers[index].program->unload(limits);
        unloadMs.push_back(milliseconds(Clock::now() - begun));
        begun = Clock::now();
        layers[index].program->load(limits);
        loadMs.push_back(milliseconds(Clock::now() - begun));
        const Evaluation e = agent.run(layers[index]);
        if (!e.ok) problem("layer " + std::to_string(index) + " did not evaluate after its reload");
      } catch (const std::exception &failure) {
        problem(std::string("unload and load: ") + failure.what());
      }
    }
  std::printf("load: %zu of %u programs (%s, %ux%u), %.1f s constructing, %s surfaces, worst relative RMS %.5f, "
              "unload %.1f ms, load %.1f ms%s%s\n",
              layers.size(), target, options.silu.c_str(), spatialRows, kChunk / spatialRows, total,
              sharedSurfacesOk ? "shared" : "per-program",
              errors.empty() ? NAN : *std::max_element(errors.begin(), errors.end()), medianOf(unloadMs),
              medianOf(loadMs), stopped.empty() ? "" : "; stopped: ", stopped.c_str());
  Object load;
  load("silu", options.silu)("width", kChunk)("spatial", std::to_string(spatialRows) + "x" + std::to_string(kChunk / spatialRows))
      ("requested", target)("max_loaded", layers.size())("construct_total_s", total)("phase_s", phaseSeconds)
      ("nonce", !options.nonce.empty())("stopped", stopped)("shared_surfaces_ok", sharedSurfacesOk)
      ("shared_surfaces_refusal", sharedRefusal)
      ("all_evaluate_ok", allOk)("evaluate_rel_rms", errors)("unload_ms", unloadMs)("load_ms", loadMs)
      ("programs", programs)("checkpoints", checkpoints);
  result("load", load.json());
  verdict("C4_programs_loaded", layers.size())("C4_all_evaluate_ok", allOk)("C4_construct_total_s", total);
}

// The shared expert's real Metal result and its routing weight in the replayed block.
struct GpuNumericRows final {
  std::vector<float> values = std::vector<float>(size_t(kChunk) * kHidden);
  std::vector<float> weight = std::vector<float>(kChunk);
  double blockNorm = 0, sharedNorm = 0;

  explicit GpuNumericRows(const Step &step) {
    const auto *routeRows = static_cast<const uint32_t *>(step.buffers.scratch.routeRows.contents());
    const auto *routing = static_cast<const float *>(step.buffers.scratch.routingWeights.contents());
    const auto *expert = static_cast<const uint16_t *>(step.buffers.scratch.expertOutput.contents());
    const auto *blockRows = static_cast<const uint16_t *>(step.buffers.output.contents());
    for (uint32_t r = 0; r < kChunk; ++r) {
      weight[r] = routing[size_t(r) * kRoutes + kTopK];
      const uint16_t *row = expert + size_t(routeRows[size_t(r) * kRoutes + kTopK]) * kHidden;
      for (uint32_t c = 0; c < kHidden; ++c) {
        const float value = values[size_t(r) * kHidden + c] = fromBf16(row[c]);
        blockNorm += std::pow(double(fromBf16(blockRows[size_t(r) * kHidden + c])), 2);
        sharedNorm += std::pow(double(weight[r]) * value, 2);
      }
    }
  }
};

double relativeRms(double difference, double norm) {
  if (norm == 0) return difference == 0 ? 0 : INFINITY;
  return std::sqrt(difference / norm);
}

double againstReference(const Reference &ref, std::span<const float> rows) {
  double difference = 0, norm = 0;
  for (size_t i = 0; i < ref.rows.size(); ++i)
    for (uint32_t c = 0; c < kHidden; ++c) {
      const double value = ref.y[i * kHidden + c];
      difference += std::pow(double(rows[size_t(ref.rows[i]) * kHidden + c]) - value, 2);
      norm += value * value;
    }
  return relativeRms(difference, norm);
}

struct NumericErrors final {
  double aneVsGpu = 0, aneVsRef = 0, gpuVsRef = 0, worst = 0, peak = 0, blockError = 0;

  NumericErrors(const Reference &ref, const GpuNumericRows &gpu, const Output &out) {
    double difference = 0, norm = 0, blockDifference = 0;
    for (uint32_t r = 0; r < kChunk; ++r) {
      double rowDifference = 0, rowNorm = 0;
      for (uint32_t c = 0; c < kHidden; ++c) {
        const size_t index = size_t(r) * kHidden + c;
        const double g = gpu.values[index], d = double(out.rounded[index]) - g;
        rowDifference += d * d;
        rowNorm += g * g;
        peak = std::max(peak, std::abs(d));
      }
      difference += rowDifference;
      norm += rowNorm;
      blockDifference += double(gpu.weight[r]) * gpu.weight[r] * rowDifference;
      worst = std::max(worst, relativeRms(rowDifference, rowNorm));
    }
    aneVsGpu = relativeRms(difference, norm);
    aneVsRef = againstReference(ref, out.rounded);
    gpuVsRef = againstReference(ref, gpu.values);
    blockError = relativeRms(blockDifference, gpu.blockNorm);
  }

  [[nodiscard]] bool passes(const Output &out) const {
    return out.nonfinite == 0 && aneVsRef <= std::max(2 * gpuVsRef, 0.005) &&
           aneVsGpu <= 0.01 && worst <= 0.05 && blockError <= 0.002;
  }
};

// Phase 2: the ANE's rows against the GPU's and against the reference.
void Run::numeric() {
  const std::vector<InputSet> sets = inputSets(options.inputs);
  Step step(gpu(), kChunk);
  std::vector<Json> cases;
  std::map<std::string, bool> passes;
  const std::vector<uint32_t> referenceRows = spacedRows(kReferenceRows);
  for (const uint32_t layer : options.layers) {
    const LayerWeights &w = weights.layer(layer);
    const BlockMoeWeights block = gpu().of(w);
    // The layer's program in each form: the loaded one where it is the form, else one more.
    std::array<std::optional<Loaded>, 2> made;
    std::array<Loaded *, 2> programs{};
    for (const bool tanh : {false, true}) {
      if (layer < layers.size() && layers[layer].tanh == tanh) {
        programs[tanh] = &layers[layer];
        continue;
      }
      try {
        made[tanh].emplace(conv(layer, makeSurfaces(backend, kChunk), tanh));
        programs[tanh] = &*made[tanh];
        std::printf("  layer %u, %s: constructed in %.2f s\n", layer, tanh ? "tanh" : "sigmoid",
                    made[tanh]->constructSeconds);
      } catch (const std::exception &failure) {
        problem("numeric program of layer " + std::to_string(layer) + ": " + failure.what());
      }
    }
    for (const InputSet &set : sets) {
      step.set(set.values, set.values);
      step.run(block);
      const GpuNumericRows gpu(step);
      const Reference ref = reference(w, set.values, referenceRows);
      const double largest = std::max({ref.maxX, ref.maxG, ref.maxU, ref.maxH, ref.maxY});
      const std::vector<uint16_t> bits = bitsOf(set.values);
      for (const bool tanh : {false, true}) {
        if (!programs[tanh]) continue;
        Loaded &p = *programs[tanh];
        Object o;
        o("layer", layer)("silu", tanh ? "tanh" : "sigmoid")("inputs", set.name);
        fill(p.surfaces, bits, kChunk);
        const Evaluation e = agent.run(p);
        if (!e.ok) {
          problem("numeric evaluation failed");
          continue;
        }
        const Output out = read(p.surfaces, kChunk);
        const NumericErrors errors(ref, gpu, out);
        const auto &[aneVsGpu, aneVsRef, gpuVsRef, worst, peak, blockError] = errors;
        o("rel_rms_ane_vs_gpu", aneVsGpu)("rel_rms_ane_vs_ref", aneVsRef)("rel_rms_ane_fp16_vs_ref", againstReference(ref, out.raw))
            ("rel_rms_gpu_vs_ref", gpuVsRef)("worst_row_rel_rms", worst)("max_abs_diff", peak)
            ("block_rel_rms", blockError)("shared_share_of_block", relativeRms(gpu.sharedNorm, gpu.blockNorm))
            ("nonfinite", out.nonfinite)("max_x", ref.maxX)("max_g", ref.maxG)("max_u", ref.maxU)("max_h", ref.maxH)
            ("max_y", ref.maxY)("fp16_headroom", 65504.0 / largest);
        // C3, on S1 to S3; S4 only has to stay finite.
        const bool finite = out.nonfinite == 0;
        const bool pass = set.name == "S4" || set.name == "S5"
                              ? finite
                              : errors.passes(out);
        o("c3_pass", pass);
        const std::string form = tanh ? "tanh" : "sigmoid";
        passes[form] = (passes.contains(form) ? passes[form] : true) && pass;
        cases.push_back(o.json());
        std::printf("  layer %2u %-7s %s: ANE/GPU %.5f, ANE/ref %.5f, GPU/ref %.5f, worst row %.5f, block %.6f, "
                    "nonfinite %llu, headroom %.0f%s\n",
                    layer, form.c_str(), set.name.c_str(), aneVsGpu, aneVsRef, gpuVsRef, worst, blockError,
                    static_cast<unsigned long long>(out.nonfinite), 65504.0 / largest, pass ? "" : "  FAILS C3");
      }
    }
  }
  result("numeric", cases);
  for (const auto &[form, pass] : passes) verdict("C3_" + form, pass);
  std::vector<std::string> kernels = step.kernels;
  result("numeric_step_kernels", Json(std::vector<Json>(kernels.begin(), kernels.end())));
}

// Beyond the brief's phases: why small rows fail, and whether a per-token scale mends them. The constant-weight
// program on tokens scaled to about unit RMS (or left as they are), with a gain on the up branch, against the
// reference; and its time on an idle GPU.
void Run::scaled(bool gate) {
  if (gate && !std::filesystem::is_directory(options.inputs))
    throw std::invalid_argument("scaled-gate requires --inputs holding layer-N.bf16 files");
  const std::vector<uint32_t> referenceRows = spacedRows(kReferenceRows);
  const ane::Surface scales = ane::Surface::create(backend, 1, kChunk, ane::Surface::Element::Float16);
  std::optional<Step> step;
  if (gate) step.emplace(gpu(), kChunk);
  std::vector<Json> cases;
  bool timed = false;
  bool passed = !options.layers.empty();
  for (const uint32_t layer : options.layers) {
    const LayerWeights &w = weights.layer(layer);
    const std::string file = gate ? (std::filesystem::path(options.inputs) /
                                    ("layer-" + std::to_string(layer) + ".bf16")).string()
                                  : options.inputs;
    if (gate && std::filesystem::file_size(file) != size_t(kChunk) * kHidden * sizeof(uint16_t))
      throw std::invalid_argument(file + " does not contain a full prefill chunk");
    const std::vector<InputSet> sets = inputSets(file);
    std::map<std::string, Reference> references;
    for (const InputSet &set : sets) references.emplace(set.name, reference(w, set.values, referenceRows));
    std::optional<BlockMoeWeights> block;
    if (gate) block.emplace(gpu().of(w));
    for (const uint32_t gain : {0u, 4u, 8u}) {
      if (gate && gain != 4) continue;
      Loaded p{layer, kChunk, true, makeSurfaces(backend, kChunk), nullptr, std::nullopt, 0};
      const Source source = scaledSource(w, p.surfaces, scales, true, gain);
      const auto begun = Clock::now();
      p.program = std::make_unique<ane::Program>(source.mil, source.blob, limits, options.cache);
      p.constructSeconds = secondsSince(begun);
      const uint32_t procedure = p.program->procedure(source.function);
      std::vector<ane::Surface> inputs;
      for (const std::string &name : p.program->inputs(procedure)) inputs.push_back(name == "x" ? p.surfaces.input : scales);
      p.binding.emplace(p.program->bind(procedure, inputs, p.surfaces.output));
      for (const bool perToken : {false, true}) {
        // The larger gain is the unscaled rows' alone: scaled rows have no room for it.
        if ((gain == 8 && perToken) || (gate && !perToken)) continue;
        for (const InputSet &set : sets) {
          // Each token's scale: the power of two nearest its RMS, or 1.
          std::vector<float> scale(kChunk, 1.0f);
          auto *x = static_cast<_Float16 *>(p.surfaces.input.buffer.contents());
          auto *tx = static_cast<_Float16 *>(scales.buffer.contents());
          const size_t stride = p.surfaces.input.strideBytes / sizeof(*x);
          for (uint32_t r = 0; r < kChunk; ++r) {
            const float *row = set.values.data() + size_t(r) * kHidden;
            double square = 0;
            for (uint32_t c = 0; c < kHidden; ++c) square += double(row[c]) * row[c];
            if (perToken && square > 0)
              scale[r] = std::exp2(std::clamp(float(std::round(0.5 * std::log2(square / kHidden))), -12.0f, 12.0f));
            tx[r] = _Float16(scale[r]);
            for (uint32_t c = 0; c < kHidden; ++c) x[c * stride + r] = _Float16(row[c] / scale[r]);
          }
          const Evaluation e = agent.run(p);
          if (!e.ok) throw std::runtime_error("a scaled evaluation failed");
          const auto *y = static_cast<const _Float16 *>(p.surfaces.output.buffer.contents());
          const Reference &ref = references.at(set.name);
          if (gate) {
            Output output = read(p.surfaces, kChunk);
            for (uint32_t row = 0; row < kChunk; ++row) {
              const float undo = std::ldexp(scale[row], -static_cast<int>(gain));
              for (uint32_t col = 0; col < kHidden; ++col) {
                const size_t index = size_t(row) * kHidden + col;
                output.raw[index] *= undo;
                output.rounded[index] = fromBf16(toBf16(output.raw[index]));
              }
            }
            step->set(set.values, set.values);
            step->run(*block);
            const NumericErrors errors(ref, GpuNumericRows(*step), output);
            const auto &[aneVsGpu, aneVsRef, gpuVsRef, worst, peak, blockError] = errors;
            const bool pass = set.name == "S4" ? output.nonfinite == 0 : errors.passes(output);
            passed &= pass;
            cases.push_back(Object()("layer", layer)("inputs", set.name)("silu", "tanh")("token_scale", true)
                                ("gain_log2", gain)("rel_rms_ane_vs_gpu", aneVsGpu)("rel_rms_ane_vs_ref", aneVsRef)
                                ("rel_rms_gpu_vs_ref", gpuVsRef)("worst_row_rel_rms", worst)("max_abs_diff", peak)
                                ("block_rel_rms", blockError)("nonfinite", output.nonfinite)("pass", pass).json());
            std::printf("  layer %2u %s: ANE/GPU %.5f, ANE/ref %.5f, GPU/ref %.5f, worst row %.5f, block %.6f, "
                        "nonfinite %llu, %s\n", layer, set.name.c_str(), aneVsGpu, aneVsRef, gpuVsRef, worst,
                        blockError, static_cast<unsigned long long>(output.nonfinite), pass ? "PASS" : "FAIL");
            continue;
          }
          double difference = 0, norm = 0, peak = 0;
          uint64_t nonfinite = 0;
          for (size_t i = 0; i < ref.rows.size(); ++i)
            for (uint32_t c = 0; c < kHidden; ++c) {
              const float raw = float(y[c * stride + ref.rows[i]]);
              nonfinite += !std::isfinite(raw);
              peak = std::max(peak, double(std::abs(raw)));
              const double value = ref.y[i * kHidden + c];
              difference += std::pow(double(fromBf16(toBf16(raw * scale[ref.rows[i]] * std::exp2(-float(gain))))) - value, 2);
              norm += value * value;
            }
          const double error = std::sqrt(difference / norm);
          cases.push_back(Object()("layer", layer)("silu", "tanh")("inputs", set.name)("token_scale", perToken)
                              ("gain_log2", gain)("rel_rms_ane_vs_ref", error)("nonfinite", nonfinite)
                              ("output_peak", peak)("output_headroom", 65504.0 / peak).json());
          std::printf("  layer %2u %s, %s, gain 2^%u: ANE/ref %.5f, nonfinite %llu, output headroom %.0f\n", layer,
                      set.name.c_str(), perToken ? "token scale" : "no scale   ", gain, error,
                      static_cast<unsigned long long>(nonfinite), 65504.0 / peak);
        }
      }
      if (gain == 4 && !timed && !gate) {
        timed = true;
        const auto time = sample(options.rounds, 3, [&](uint32_t) -> Loaded & { return p; });
        Object o;
        add(o, time.first)("construct_s", p.constructSeconds);
        result("scaled_latency_back_to_back", o.json());
        std::printf("  the scaled program, back to back: median %.3f ms (p10 %.3f, p90 %.3f)\n", time.first.median,
                    time.first.p10, time.first.p90);
      }
    }
  }
  result(gate ? "scaled_gate" : "scaled_numeric", cases);
  if (gate) {
    verdict("scaled_gate_pass", passed);
    scaledGatePassed = passed;
  }
}

// Phase 3: an evaluation's time while the GPU idles.
void Run::latency() {
  std::vector<Json> entries, conversions;
  const std::vector<uint16_t> bits = bitsOf(inputSets({})[1].values);
  const auto record = [&](uint32_t rows, const char *mode, const std::pair<Stats, Stats> &s) {
    Object o;
    o("rows", rows)("mode", mode);
    add(o, s.first)("wake_median_ms", s.second.median);
    entries.push_back(o.json());
    std::printf("  %4u tokens, %-18s median %.3f ms (p10 %.3f, p90 %.3f, max %.3f), wake %.3f ms\n", rows, mode,
                s.first.median, s.first.p10, s.first.p90, s.first.max, s.second.median);
  };
  const auto pace = [](Clock::time_point &next) {
    sleepUntil(next);
    next = Clock::now() + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double, std::milli>(kCadenceMs));
  };
  for (const uint32_t rows : options.rows) {
    Loaded *program = widthProgram(rows);
    if (!program) continue;
    const uint32_t live = std::min(rows, program->width);
    const double in = fill(program->surfaces, bits, live);
    std::vector<double> kept;
    record(rows, "back_to_back", sample(options.rounds, 3, [&](uint32_t) -> Loaded & { return *program; }, &kept));
    idleMedian[rows] = medianOf(kept);
    Clock::time_point next = Clock::now();
    record(rows, "cadence", sample(options.rounds, 3, [&](uint32_t) -> Loaded & {
             pace(next);
             return *program;
           }));
    const Output out = read(program->surfaces, live);
    conversions.push_back(Object()("rows", rows)("width", program->width)("in", in)("out", out.ms)
                              ("construct_s", program->constructSeconds).json());
  }
  if (layers.size() > 1) {
    // Production takes another layer's program each layer-step.
    const auto rotating = [&](uint32_t i) -> Loaded & { return layers[i % layers.size()]; };
    const uint32_t count = std::max<uint32_t>(options.rounds, 2 * uint32_t(layers.size()));
    std::vector<double> kept;
    const auto back = sample(count, uint32_t(layers.size()), rotating, &kept);
    rotatingMedian = back.first.median;
    record(kChunk, "rotating", back);
    Clock::time_point next = Clock::now();
    record(kChunk, "rotating_cadence", sample(count, 3, [&](uint32_t i) -> Loaded & {
             pace(next);
             return rotating(i);
           }));
    // The first evaluations after an idle, of eight programs in a row and of one program eight times: whether the
    // wake is paid once or per program, and what of it is the Neural Engine coming back up to speed.
    std::vector<Json> idles;
    for (const uint32_t idleSeconds : {2u, 20u}) {
      const uint32_t trials = 2, run = std::min<uint32_t>(8, uint32_t(layers.size()));
      std::vector<std::vector<double>> byPosition(run), sameByPosition(run);
      for (uint32_t trial = 0; trial < 2 * trials; ++trial) {
        std::this_thread::sleep_for(std::chrono::seconds(idleSeconds));
        for (uint32_t i = 0; i < run; ++i) {
          const bool same = trial % 2;
          const Evaluation e = agent.run(layers[same ? 0 : (trial / 2 * run + i) % layers.size()]);
          (same ? sameByPosition : byPosition)[i].push_back(e.ok ? e.ms : NAN);
        }
      }
      std::vector<double> medians, sameMedians, later, sameLater;
      for (uint32_t i = 0; i < run; ++i) {
        medians.push_back(medianOf(byPosition[i]));
        sameMedians.push_back(medianOf(sameByPosition[i]));
        if (!i) continue;
        for (const double ms : byPosition[i]) later.push_back(ms - rotatingMedian);
        for (const double ms : sameByPosition[i]) sameLater.push_back(ms - rotatingMedian);
      }
      const double first = medians.front() - rotatingMedian, excess = medianOf(later), sameExcess = medianOf(sameLater);
      idles.push_back(Object()("idle_s", idleSeconds)("trials", trials)("ms_by_position", medians)
                          ("same_program_ms_by_position", sameMedians)("first_excess_ms", first)
                          ("later_excess_median_ms", excess)("later_excess_max_ms", statsOf(later).max)
                          ("same_program_later_excess_median_ms", sameExcess).json());
      std::printf("  after %2u s idle: first %.3f ms (+%.3f), later programs +%.3f ms median (max +%.3f); one program "
                  "again and again: first %.3f ms, later +%.3f ms median\n",
                  idleSeconds, medians.front(), first, excess, statsOf(later).max, sameMedians.front(), sameExcess);
      if (idleSeconds == 20)
        verdict("C4_wake_later_excess_ms", excess)("C4_wake_first_excess_ms", first)
            ("C4_wake_same_program_later_excess_ms", sameExcess);
    }
    result("idle_wake", idles);
  }
  result("latency_idle", entries);
  result("cpu_convert_ms", conversions);
}

// Phase 4: beside a busy GPU, and what the shared slice costs the GPU.
void Run::beside() {
  Step &x = step("x", kChunk, 101);
  std::vector<ComputeDispatch> load;
  append(load, x.passes, kLoadRepeats);
  x.shared(true);
  std::vector<double> alone;
  for (uint32_t i = 0; i < options.rounds + 1; ++i) {
    const double ms = backend.submitCommandAsync(load).wait().gpuSeconds * 1e3 / kLoadRepeats;
    if (i) alone.push_back(ms);
  }
  const double aloneMs = medianOf(alone);
  std::printf("  GPU alone: %.3f ms a pass pair of %u rows\n", aloneMs, kChunk);
  std::vector<Json> entries;
  for (const uint32_t rows : options.rows) {
    Loaded *program = widthProgram(rows);
    if (!program) continue;
    std::vector<double> ane, gpuMs;
    uint32_t dropped = 0;
    for (uint32_t round = 0; round < options.rounds; ++round) {
      auto ended = std::make_shared<std::atomic<Clock::rep>>(0);
      const auto submitted = Clock::now();
      metal::CommandTicket ticket = backend.submitCommandAsync(
          std::span<const ComputeDispatch>(load), [ended] { *ended = Clock::now().time_since_epoch().count(); });
      std::vector<Evaluation> evaluations;
      for (uint32_t i = 0; i < 4; ++i) {
        sleepUntil(submitted + std::chrono::milliseconds(3 + 20 * i));
        evaluations.push_back(agent.run(*program));
      }
      gpuMs.push_back(ticket.wait().gpuSeconds * 1e3 / kLoadRepeats);
      const Clock::rep end = ended->load();
      for (const Evaluation &e : evaluations) {
        if (!e.ok) throw std::runtime_error("an ANE evaluation beside the GPU failed");
        // Only those the GPU was busy through.
        if (end && e.done.time_since_epoch().count() <= end) ane.push_back(e.ms);
        else ++dropped;
      }
    }
    const Stats s = statsOf(ane);
    const double besideMs = medianOf(gpuMs);
    besideMedian[rows] = s.median;
    besideP90[rows] = s.p90;
    Object o;
    o("rows", rows)("width", program->width);
    add(o, s)("dropped", dropped)("gpu_alone_ms", aloneMs)("gpu_beside_ms", besideMs)
        ("gpu_slowdown_pct", 100 * (besideMs / aloneMs - 1))
        ("ane_slowdown_pct", idleMedian.contains(rows) ? Json(100 * (s.median / idleMedian[rows] - 1)) : Json());
    entries.push_back(o.json());
    std::printf("  %4u tokens beside the GPU: median %.3f ms (p90 %.3f, max %.3f, %zu kept); GPU %.3f ms (%+.1f%%)\n",
                rows, s.median, s.p90, s.max, s.n, besideMs, 100 * (besideMs / aloneMs - 1));
  }
  result("beside", entries);
  // The expert passes with and without the shared slice's tiles, alternating; and each dispatch on its own.
  std::vector<Json> costs;
  for (const uint32_t rows : {kChunk, kTail}) {
    Step &y = step("y", rows, 202 + rows);
    if (!y.tilesError.empty()) continue;
    std::vector<ComputeDispatch> passes;
    append(passes, y.passes, kLoadRepeats);
    std::vector<double> all, without;
    for (uint32_t i = 0; i < options.rounds + 1; ++i) {
      y.shared(true);
      const double a = backend.submitCommandAsync(passes).wait().gpuSeconds * 1e3 / kLoadRepeats;
      y.shared(false);
      const double b = backend.submitCommandAsync(passes).wait().gpuSeconds * 1e3 / kLoadRepeats;
      if (!i) continue;
      all.push_back(a);
      without.push_back(b);
    }
    y.shared(true);
    std::map<std::string, std::vector<double>> each;
    for (uint32_t i = 0; i < 5; ++i)
      for (const auto &[name, seconds] : benchmark::replayDispatches(backend, y.graph.dispatches()))
        each[name].push_back(seconds * 1e3);
    Object dispatches;
    for (const auto &[name, ms] : each) dispatches(name, medianOf(ms));
    const double allMs = medianOf(all), withoutMs = medianOf(without);
    std::vector<double> differences;
    for (size_t i = 0; i < all.size(); ++i) differences.push_back(all[i] - without[i]);
    const Stats d = statsOf(differences);
    windowMs[rows] = withoutMs;
    sharedSliceMs[rows] = d.median;
    costs.push_back(Object()("rows", rows)("tiles", y.full.tiles)("shared_tiles", y.sharedTiles)
                        ("passes_all_ms", allMs)("passes_no_shared_ms", withoutMs)("shared_slice_ms", d.median)
                        ("shared_slice_p10_ms", d.p10)("shared_slice_p90_ms", d.p90)
                        ("shared_share_of_passes", d.median / allMs)("dispatch_alone_ms", dispatches.json()).json());
    std::printf("  %4u rows: passes %.3f ms, without the shared tiles %.3f ms, shared slice %.3f ms (%.1f%% of the "
                "passes; %u of %u tiles)\n",
                rows, allMs, withoutMs, d.median, 100 * d.median / allMs, y.sharedTiles, y.full.tiles);
  }
  result("gpu", costs);
}

// Phase 5 for chunks of `rows` rows: the variants' commands in turn, there and back.
Json Run::commandRows(uint32_t rows) {
  Step &x = step("x", rows, 101), &y = step("y", rows, 202 + rows);
  if (!y.tilesError.empty()) throw std::runtime_error("no command phase: " + y.tilesError);
  x.shared(true);
  struct Variant final {
    std::string name;
    bool measured = false, sharedTiles = true, events = false;
    // The program of each layer-step, or none for an agent that only raises the event.
    std::vector<Loaded *> programs;
    std::vector<double> gpu, buffers, wall, job, longest;
    uint32_t failed = 0;
    // Whether each command takes the next kCommandLayers of the programs in turn, and its commands so far.
    bool rotates = false;
    uint32_t commands = 0;
  };
  std::vector<Variant> variants;
  const auto variant = [&](const std::string &name, bool measured, bool sharedTiles, bool events,
                           std::vector<Loaded *> programs = {}) {
    Variant v;
    v.name = name;
    v.measured = measured;
    v.sharedTiles = sharedTiles;
    v.events = events;
    v.programs = std::move(programs);
    variants.push_back(std::move(v));
  };
  variant("standin", false, true, false);
  variant("base", true, true, false);
  variant("ideal", true, false, false);
  variant("control", true, true, true);
  const auto split = [&](const std::string &name, const std::vector<Loaded *> &programs) {
    if (!programs.empty()) variant(name, true, false, true, programs);
  };
  // A layer's own program each layer-step, kChunk tokens wide (a shorter chunk's rows padded).
  std::vector<Loaded *> own;
  for (uint32_t i = 0; i < kCommandLayers && options.runs("command") && !layers.empty(); ++i)
    own.push_back(&layers[i % layers.size()]);
  split("split", own);
  // The same over every layer's program in turn: a program then comes round as seldom as the layers allow.
  if (options.runs("command") && layers.size() > kCommandLayers) {
    std::vector<Loaded *> all;
    for (Loaded &p : layers) all.push_back(&p);
    split("split_every_layer", all);
    variants.back().rotates = true;
  }
  if (rows != kChunk && widths.contains(rows) && options.runs("command"))
    split("split_native", std::vector<Loaded *>(kCommandLayers, &widths.at(rows)));
  if (b16) split("split_b16", std::vector<Loaded *>(kCommandLayers, &*b16));
  for (Variant &v : variants)
    for (Loaded *p : v.programs) fill(p->surfaces, bitsOf(routedRows(std::min(rows, p->width), 303)), std::min(rows, p->width));

  auto handoff = std::make_unique<ane::Handoff>(backend, std::chrono::seconds(2));
  const auto runOnce = [&](Variant &v, bool record) {
    std::vector<ComputeDispatch> dispatches;
    std::vector<EventStep> events;
    std::vector<std::pair<uint64_t, uint64_t>> jobs;
    for (uint32_t layer = 0; layer < kCommandLayers; ++layer) {
      // What a layer-step runs besides its experts, stood in for by two pass pairs of other buffers.
      append(dispatches, x.passes, 2);
      if (!v.measured) continue;
      append(dispatches, y.gather);
      if (v.events) {
        const uint64_t ready = handoff->next(), done = handoff->next();
        jobs.emplace_back(ready, done);
        events.push_back({dispatches.size(), handoff->event(), ready, EventStep::Kind::Signal});
      }
      append(dispatches, y.passes);
      if (v.events) events.push_back({dispatches.size(), handoff->event(), jobs.back().second, EventStep::Kind::Wait});
      append(dispatches, y.combine);
    }
    y.shared(v.sharedTiles);
    metal::CommandTicket ticket = backend.submitCommandAsync(metal::Command{dispatches, events});
    // Queued once the command is submitted, as the dense split queues its jobs (ops/AneFfn.cpp).
    for (size_t i = 0; i < jobs.size(); ++i) {
      Loaded *program = v.programs.empty() ? nullptr
                        : v.programs[(v.rotates ? v.commands * kCommandLayers + i : i) % v.programs.size()];
      handoff->queue(jobs[i].first, jobs[i].second,
                     [&](const metal::SharedEvent &event, uint64_t wait, uint64_t signal, ane::Handoff::Report report) {
                       if (program) {
                         program->program->enqueue(*program->binding, event, wait, signal, std::move(report));
                         return;
                       }
                       event.notify(wait, [event, signal, report] {
                         event.signal(signal);
                         report(true);
                       });
                     });
    }
    const metal::CommandTiming timing = ticket.wait();
    ++v.commands;
    y.shared(true);
    std::optional<ane::Handoff::Ran> ran = ane::Handoff::Ran{};
    if (v.events) {
      ran = handoff->finish();
      if (!ran || handoff->retired()) {
        // A retired handoff let the GPU through: the round is no split.
        if (record) {
          ++v.failed;
          problem(v.name + " at " + std::to_string(rows) + " rows: " + handoff->reason());
        }
        handoff = std::make_unique<ane::Handoff>(backend, std::chrono::seconds(2));
        return;
      }
    }
    if (!record) return;
    v.gpu.push_back(timing.gpuSeconds * 1e3);
    v.buffers.push_back(timing.bufferSeconds * 1e3);
    v.wall.push_back(timing.wallSeconds * 1e3);
    v.job.push_back(milliseconds(ran->total) / kCommandLayers);
    v.longest.push_back(milliseconds(ran->longest));
  };
  // The unrecorded first command of each variant; a split's must write its programs' outputs.
  for (Variant &v : variants) {
    for (Loaded *p : v.programs) std::memset(p->surfaces.output.buffer.contents(), 0, p->surfaces.output.buffer.sizeBytes());
    runOnce(v, false);
    for (size_t i = 0; i < std::min<size_t>(v.programs.size(), kCommandLayers); ++i) {
      const Loaded *p = v.programs[i];
      const auto *y = static_cast<const _Float16 *>(p->surfaces.output.buffer.contents());
      const size_t stride = p->surfaces.output.strideBytes / sizeof(*y);
      double sum = 0;
      for (uint32_t c = 0; c < kHidden; ++c) sum += std::abs(double(y[c * stride + (rows - 1)]));
      if (!(sum > 0) || !std::isfinite(sum)) problem(v.name + " at " + std::to_string(rows) + " rows left an output unwritten");
    }
  }
  for (uint32_t round = 0; round < options.commandRounds; ++round)
    for (size_t i = 0; i < variants.size(); ++i) runOnce(variants[round % 2 ? variants.size() - 1 - i : i], true);

  const auto find = [&](const std::string &name) -> const Variant * {
    for (const Variant &v : variants)
      if (v.name == name) return &v;
    return nullptr;
  };
  const Variant &standin = *find("standin"), &base = *find("base"), &ideal = *find("ideal"), &control = *find("control");
  const double standinMs = medianOf(standin.gpu);
  const auto step = [&](const Variant &v) { return (medianOf(v.gpu) - standinMs) / kCommandLayers; };
  Object o;
  o("rows", rows)("rounds", options.commandRounds)("layer_steps", kCommandLayers)
      ("standin_command_ms", standinMs)("standin_ms", standinMs / kCommandLayers)("base_ms", step(base))
      ("ideal_ms", step(ideal))("control_ms", step(control))("shared_value_ms", step(base) - step(ideal))
      ("boundary_cost_ms", step(control) - step(base));
  std::printf("  %4u rows: stand-in %.3f, base %.3f, ideal %.3f, control %.3f ms a layer-step; shared value %.3f, "
              "boundary %.3f\n",
              rows, standinMs / kCommandLayers, step(base), step(ideal), step(control), step(base) - step(ideal),
              step(control) - step(base));
  std::vector<Json> raw;
  for (const Variant &v : variants)
    raw.push_back(Object()("variant", v.name)("gpu_ms", v.gpu)("buffer_ms", v.buffers)("wall_ms", v.wall)
                      ("gpu_median_ms", medianOf(v.gpu))("buffer_median_ms", medianOf(v.buffers))
                      ("wall_median_ms", medianOf(v.wall))("failed_rounds", v.failed).json());
  o("per_variant", raw);
  for (const Variant &v : variants) {
    if (v.programs.empty()) continue;
    // Round by round against the base of the same round.
    std::vector<double> net;
    for (size_t i = 0; i < std::min(v.gpu.size(), base.gpu.size()); ++i)
      net.push_back((base.gpu[i] - v.gpu[i]) / kCommandLayers);
    const Stats n = statsOf(net);
    const double saving = step(base) - step(v);
    Object s;
    s("width", v.programs.front()->width)(v.name + "_ms", step(v))("net_saving_ms", saving)
        ("net_saving_by_round_ms", net)("net_saving_min_ms", n.min)("net_saving_max_ms", n.max)
        ("every_round_positive", !net.empty() && n.min > 0)("over_ideal_ms", step(v) - step(ideal))
        ("ane_job_ms", medianOf(v.job))("ane_job_max_ms", statsOf(v.job).max)("ane_longest_ms", statsOf(v.longest).max)
        ("handoff_ok", v.failed == 0 && !v.gpu.empty())("failed_rounds", v.failed);
    o(v.name, s.json());
    netSaving[v.name][rows] = {saving, n.min, n.max, double(v.failed == 0 && !net.empty() && n.min > 0)};
    std::printf("  %4u rows, %-12s %.3f ms a layer-step: net saving %.3f ms (rounds %.3f to %.3f), over ideal %.3f, "
                "ANE job %.3f ms (longest %.3f)%s\n",
                rows, v.name.c_str(), step(v), saving, n.min, n.max, step(v) - step(ideal), medianOf(v.job),
                statsOf(v.longest).max, v.failed ? ", FAILED ROUNDS" : "");
  }
  return o.json();
}

void Run::command() {
  // Past 20 ms on an idle GPU the program cannot fit the passes' window: nothing to price.
  const double a = idleMedian.contains(kChunk) ? idleMedian[kChunk] : NAN;
  if (options.runs("latency") && !(a <= 20) && !(b16IdleMedian <= 20)) {
    result("command_skipped", "the idle-GPU median at 2048 tokens is past 20 ms for both programs");
    std::printf("  skipped: the idle-GPU median at %u tokens is past 20 ms for both programs\n", kChunk);
    return;
  }
  std::vector<Json> entries;
  for (const uint32_t rows : {kChunk, kTail}) entries.push_back(commandRows(rows));
  result("command", entries);
  // A 3763-token prompt is 40 layers of a full chunk and of a 1715-row one; the allowance is the GPU pack and
  // join an engine path adds, 0.1 ms each a layer-step, which this benchmark does not run.
  Object projections;
  for (const auto &[name, byRows] : netSaving) {
    if (!byRows.contains(kChunk) || !byRows.contains(kTail)) continue;
    const auto &full = byRows.at(kChunk), &tail = byRows.at(kTail);
    const double allowance = 16, saving = 40 * (full[0] + tail[0]), low = 40 * (full[1] + tail[1]),
                 high = 40 * (full[2] + tail[2]);
    const char *c1 = full[0] >= 1.0 && tail[0] >= 0.8 && full[3] && tail[3] ? "GO"
                     : full[0] <= 0.4                                       ? "NO-GO"
                                                                            : "IN-BETWEEN";
    projections(name, Object()("net_2048_ms", full[0])("net_1715_ms", tail[0])("saving_ms_per_prompt", saving)
                          ("allowance_ms", allowance)("net_ms_per_prompt", saving - allowance)
                          ("net_low_ms_per_prompt", low - allowance)("net_high_ms_per_prompt", high - allowance)
                          ("pct_of_3942_9", 100 * (saving - allowance) / kPromptMs)("C1", c1).json());
    verdict("C1_" + name, c1);
    std::printf("  %s: %.1f ms a prompt less %.0f = %.1f ms (%.2f%% of %.1f; by round %.1f to %.1f): C1 %s\n",
                name.c_str(), saving, allowance, saving - allowance, 100 * (saving - allowance) / kPromptMs, kPromptMs,
                low - allowance, high - allowance, c1);
  }
  result("projection", projections.json());
}

// Phase b16: the one-program form at kChunk tokens, on layer 0's weights.
void Run::b16Load() {
  Object o;
  const LayerWeights &w = weights.layer(0);
  b16Weights.emplace(makeWeightSurfaces(backend, w));
  const Surfaces surfaces = makeSurfaces(backend, kChunk);
  const bool tanh = options.silu == "tanh";
  const Source source = matmulSource(surfaces, *b16Weights, tanh, options.nonce);
  Loaded loaded{0, kChunk, tanh, surfaces, nullptr, std::nullopt, 0};
  try {
    const auto begun = Clock::now();
    loaded.program = std::make_unique<ane::Program>(source.mil, std::span<const uint8_t>(), limits, options.cache);
    loaded.constructSeconds = secondsSince(begun);
    const uint32_t procedure = loaded.program->procedure(source.function);
    std::vector<ane::Surface> inputs;
    for (const std::string &name : loaded.program->inputs(procedure))
      inputs.push_back(name == "x" ? loaded.surfaces.input
                       : name == "wg" ? b16Weights->gate
                       : name == "wu" ? b16Weights->up
                                      : b16Weights->down);
    loaded.binding.emplace(loaded.program->bind(procedure, inputs, loaded.surfaces.output));
  } catch (const std::exception &failure) {
    problem(std::string("B16 program: ") + failure.what());
    result("b16", o("ok", false)("error", failure.what()).json());
    return;
  }
  b16.emplace(std::move(loaded));
  o("ok", true)("silu", options.silu)("construct_s", b16->constructSeconds);
  std::printf("  B16 program constructed in %.2f s\n", b16->constructSeconds);
  // Its rows against the reference and against the constant-weight program's, and its time on an idle GPU.
  std::vector<Json> cases;
  const std::vector<InputSet> sets = inputSets({});
  for (const size_t index : {size_t(1), size_t(2)}) {
    const InputSet &set = sets[index];
    const std::vector<uint16_t> bits = bitsOf(set.values);
    fill(b16->surfaces, bits, kChunk);
    const Evaluation e = agent.run(*b16);
    if (!e.ok) {
      problem("B16 evaluation failed");
      continue;
    }
    const Output out = read(b16->surfaces, kChunk);
    const Reference ref = reference(w, set.values, spacedRows(kReferenceRows));
    double difference = 0, norm = 0;
    for (size_t i = 0; i < ref.rows.size(); ++i)
      for (uint32_t c = 0; c < kHidden; ++c) {
        const double value = ref.y[i * kHidden + c];
        difference += std::pow(double(out.rounded[size_t(ref.rows[i]) * kHidden + c]) - value, 2);
        norm += value * value;
      }
    Object c;
    c("layer", 0)("inputs", set.name)("rel_rms_ane_vs_ref", std::sqrt(difference / norm))("nonfinite", out.nonfinite);
    if (!layers.empty() && layers.front().tanh == tanh) {
      fill(layers.front().surfaces, bits, kChunk);
      if (agent.run(layers.front()).ok) {
        const Output a = read(layers.front().surfaces, kChunk);
        double d = 0, n = 0;
        for (size_t i = 0; i < a.raw.size(); ++i) {
          d += std::pow(double(out.raw[i]) - a.raw[i], 2);
          n += double(a.raw[i]) * a.raw[i];
        }
        c("rel_rms_vs_constant_program", std::sqrt(d / n));
      }
    }
    cases.push_back(c.json());
    std::printf("  B16 layer 0 %s: ANE/ref %.5f, nonfinite %llu\n", set.name.c_str(), std::sqrt(difference / norm),
                static_cast<unsigned long long>(out.nonfinite));
  }
  o("numeric", cases);
  std::vector<double> kept;
  const auto timed = sample(options.rounds, 3, [&](uint32_t) -> Loaded & { return *b16; }, &kept);
  b16IdleMedian = timed.first.median;
  Object l;
  add(l, timed.first)("wake_median_ms", timed.second.median);
  o("latency_back_to_back", l.json());
  std::printf("  B16 at %u tokens, back to back: median %.3f ms (p10 %.3f, p90 %.3f)\n", kChunk, timed.first.median,
              timed.first.p10, timed.first.p90);
  result("b16", o.json());
}

uint64_t directoryBytes(const std::filesystem::path &directory, uint64_t &entries) {
  uint64_t bytes = 0;
  std::error_code error;
  for (const auto &entry : std::filesystem::recursive_directory_iterator(directory, error)) {
    if (entry.is_regular_file(error)) bytes += entry.file_size(error);
    else if (entry.is_directory(error) && entry.path().parent_path() == directory) ++entries;
  }
  return bytes;
}

} // namespace

int main(int argc, char **argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  Options options;
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <metallib> <model bundle> [--phase ...] [--out file.json] (see the source)\n", argv[0]);
    return 2;
  }
  options.metallib = argv[1];
  options.bundle = argv[2];
  for (int i = 3; i < argc; ++i) {
    const std::string name = argv[i], value = i + 1 < argc ? argv[i + 1] : "";
    const auto taken = [&] {
      if (++i >= argc) throw std::invalid_argument(name + " takes a value");
      return value;
    };
    try {
      if (name == "--layers") options.layers = numbers(taken());
      else if (name == "--rows") options.rows = numbers(taken());
      else if (name == "--rounds") options.rounds = uint32_t(std::stoul(taken()));
      else if (name == "--command-rounds") options.commandRounds = uint32_t(std::stoul(taken()));
      else if (name == "--programs") options.programs = std::min<uint32_t>(kLayers, uint32_t(std::stoul(taken())));
      else if (name == "--compile-budget") options.compileBudget = std::stod(taken());
      else if (name == "--nonce") options.nonce = taken();
      else if (name == "--inputs") options.inputs = taken();
      else if (name == "--cache") options.cache = taken();
      else if (name == "--commit") options.commit = taken();
      else if (name == "--out") options.out = taken();
      else if (name == "--silu") options.silu = taken();
      else if (name == "--spatial") options.spatialRows = uint32_t(std::stoul(taken()));
      else if (name == "--phase") {
        const std::string phases = taken();
        if (phases != "all") {
          options.phases.clear();
          std::stringstream stream(phases);
          for (std::string phase; std::getline(stream, phase, ',');) options.phases.insert(phase);
        }
      } else throw std::invalid_argument("unknown argument " + name);
    } catch (const std::exception &error) {
      std::fprintf(stderr, "%s\n", error.what());
      return 2;
    }
  }
  if (options.silu != "sigmoid" && options.silu != "tanh") return 2;
  if (getenv("MTL_SHADER_VALIDATION")) {
    std::fprintf(stderr, "the Neural Engine cannot share an event Metal's validation layer wraps\n");
    return 2;
  }
  MetalBackend backend(options.metallib);
  const auto &device = backend.capabilities();
  std::printf("%s, GPU family %u, %u cores\n", device.deviceName.c_str(), device.appleGpuFamily, device.gpuCoreCount);
  if (const auto reason = ane::unavailable()) {
    std::fprintf(stderr, "no Neural Engine program can run: %s\n", reason->c_str());
    return 2;
  }
  // A cache of this benchmark's own, so that the engine's programs and its are told apart.
  if (options.cache.empty()) options.cache = (ane::cacheDirectory().parent_path() / "splash-ane-p3").string();
  Run run(options, backend);
  run.spatialRows = options.spatialRows;
  char date[32];
  const std::time_t now = std::time(nullptr);
  std::strftime(date, sizeof date, "%Y-%m-%dT%H:%M:%S", std::localtime(&now));
  std::vector<Json> phases(options.phases.begin(), options.phases.end());
  run.result("schema", "splash-p3-moe-shared-ane/1")("commit", options.commit)("date", date)
      ("device", device.deviceName)("gpu_family", device.appleGpuFamily)("gpu_cores", device.gpuCoreCount)
      ("macos", std::to_string(device.macosMajor) + "." + std::to_string(device.macosMinor) + "." +
                    std::to_string(device.macosPatch))
      ("phases", phases)("rounds", options.rounds)("silu", options.silu);
  const auto phase = [&](const char *name, bool wanted, auto &&body) {
    if (!wanted) return;
    std::printf("phase %s\n", name);
    const auto begun = Clock::now();
    try {
      body();
    } catch (const std::exception &error) {
      run.problem(std::string("phase ") + name + ": " + error.what());
    }
    std::printf("phase %s took %.1f s\n", name, secondsSince(begun));
  };
  phase("0 (weights)", true, [&] {
    const auto begun = Clock::now();
    uint32_t loaded = 0;
    for (uint32_t layer = 0; layer < kLayers; ++layer, ++loaded) static_cast<void>(run.weights.layer(layer));
    std::printf("  %u layers' shared experts in %.1f s; af8g128 plane formula %s\n", loaded, secondsSince(begun),
                run.weights.planeFormulaOk.value_or(false) ? "holds" : "DOES NOT HOLD");
    run.result("weights", Object()("layers", loaded)("format", "af8g128")
                              ("plane_formula_ok", run.weights.planeFormulaOk.value_or(false)).json());
    if (!run.weights.planeFormulaOk.value_or(false)) run.problem("the af8g128 plane formula does not hold");
  });
  const bool gpuPhases = options.runs("numeric") || options.runs("beside") || options.runs("command") ||
                         options.runs("b16") || options.runs("scaled-gate");
  phase("0 (GPU plan)", gpuPhases, [&] {
    const MoePlan plan = run.gpu().plan(kChunk);
    const bool mma = plan.configuration().ggufTile == ops::MoeGgufTile::Mma;
    Step &x = run.step("x", kChunk, 101);
    std::vector<Json> kernels(x.kernels.begin(), x.kernels.end());
    std::printf("  plan: %s tiles of %u rows; %u tiles (%u shared) at %u rows\n", mma ? "MMA" : "staged",
                plan.tileRows(), x.full.tiles, x.sharedTiles, kChunk);
    for (const std::string &kernel : x.kernels) std::printf("    %s\n", kernel.c_str());
    run.result("plan", Object()("tile", mma ? "mma" : "staged")("tile_rows", plan.tileRows())("kernels", kernels)
                           ("tiles_2048", x.full.tiles)("tile_order_ok", x.tilesError.empty()).json());
    if (!mma || plan.tileRows() != 32) run.problem("the device's plan is not MMA tiles of 32 rows");
  });
  phase("1 (load)", options.runs("load") || options.runs("latency") || options.runs("beside") || options.runs("command"),
        [&] { run.load(); });
  phase("2 (numeric)", options.runs("numeric"), [&] { run.numeric(); });
  phase("scaled (beyond the brief)", options.runs("scaled"), [&] { run.scaled(); });
  phase("scaled-gate", options.runs("scaled-gate"), [&] { run.scaled(true); });
  phase("b16 (program)", options.runs("b16"), [&] { run.b16Load(); });
  phase("3 (latency)", options.runs("latency"), [&] { run.latency(); });
  phase("4 (beside)", options.runs("beside"), [&] { run.beside(); });
  phase("5 (command)", options.runs("command") || options.runs("b16"), [&] { run.command(); });

  // The window criterion, where the phases that measure it ran: the full-width program beside a busy GPU against
  // the passes without the shared tiles at each chunk size.
  for (const uint32_t rows : {kChunk, kTail})
    if (run.besideMedian.contains(kChunk) && run.windowMs.contains(rows)) {
      const double window = run.windowMs[rows], median = run.besideMedian[kChunk], p90 = run.besideP90[kChunk];
      run.verdict("C2_" + std::to_string(rows),
                  Object()("window_ms", window)("allowed_median_ms", 0.75 * window)("ane_median_ms", median)
                      ("ane_p90_ms", p90)("pass", median <= 0.75 * window && p90 <= window).json());
    }
  uint64_t entries = 0;
  const uint64_t bytes = directoryBytes(options.cache, entries);
  run.result("ane_cache", Object()("directory", std::filesystem::path(options.cache).filename().string())
                              ("programs", entries)("bytes", bytes).json());
  std::printf("ANE cache: %llu programs, %.1f MiB of sources\n", static_cast<unsigned long long>(entries),
              double(bytes) / (1 << 20));
  run.result("verdict", run.verdict.json())("problems", run.problems);
  const std::string text = run.result.json().text() + "\n";
  if (options.out.empty()) {
    std::fputs(text.c_str(), stdout);
  } else {
    std::ofstream(options.out) << text;
    std::printf("wrote %s\n", options.out.c_str());
  }
  return options.runs("scaled-gate") && (!run.scaledGatePassed || !run.problems.empty()) ? 1 : 0;
}
