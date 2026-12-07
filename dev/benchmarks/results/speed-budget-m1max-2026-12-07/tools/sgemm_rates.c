// Round 6 sizing: dense fp32 matrix products of Qwen4-35B-A3B prefill shapes on the CPU through Accelerate's
// cblas_sgemm. Activations X are row-major [rows][K]; weights W are row-major [N][K] as a checkpoint stores them, so
// Y[rows][N] = X * W^T (CblasTrans on W). An upper bound for a CPU path: the weights are already fp32 (no
// dequantization), resident and warm.
//
//   sgemm_rates table [repeats] [warmup]       every shape, medians of `repeats` after `warmup` untimed products
//   sgemm_rates loop SHAPE SECONDS             one shape back to back for SECONDS; one line per product with its
//                                              start and end on the uptime clock (CLOCK_UPTIME_RAW, ns), for
//                                              lining up with another process, the product's time, its rate,
//                                              and the wall clock at its end (CLOCK_REALTIME, s)
// Threading follows VECLIB_MAXIMUM_THREADS from the environment (unset: Accelerate's default).
// Build: clang -O2 -o sgemm_rates sgemm_rates.c -framework Accelerate
#define ACCELERATE_NEW_LAPACK 1
#include <Accelerate/Accelerate.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
  const char *name;
  int rows;
  int parts;            // products in one timed unit
  int k[3], n[3];       // each part: K > N
} Shape;

static const Shape kShapes[] = {
    {"expert2048", 2048, 3, {2048, 2048, 512}, {512, 512, 2048}},   // gate, up, down of one expert, a full chunk
    {"expert384", 384, 3, {2048, 2048, 512}, {512, 512, 2048}},     // the same, 384 rows
    {"gate2048", 2048, 1, {2048}, {512}},                           // one 2048>512 part alone
    {"down2048", 2048, 1, {512}, {2048}},                           // the 512>2048 part alone
    {"gdnin2048", 2048, 1, {2048}, {12544}},                        // GDN input projection
    {"hcdown2048", 2048, 1, {8192}, {256}},                         // hyper-connection down, 8192>256
};
enum { kShapeCount = sizeof kShapes / sizeof kShapes[0] };

static uint64_t now_ns(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

static float *filled(size_t count, uint32_t seed) {
  float *p = malloc(count * sizeof(float));
  if (!p) { fprintf(stderr, "out of memory\n"); exit(1); }
  for (size_t i = 0; i < count; ++i) {
    seed = seed * 1664525u + 1013904223u;
    p[i] = ((float)(seed >> 8) / 16777216.0f - 0.5f) * 0.125f;
  }
  return p;
}

typedef struct { float *x[3], *w[3], *y[3]; } Buffers;

static Buffers alloc(const Shape *s) {
  Buffers b;
  for (int i = 0; i < s->parts; ++i) {
    b.x[i] = filled((size_t)s->rows * s->k[i], 11u + i);
    b.w[i] = filled((size_t)s->n[i] * s->k[i], 101u + i);
    b.y[i] = filled((size_t)s->rows * s->n[i], 7u);
  }
  return b;
}
static void release(const Shape *s, Buffers *b) {
  for (int i = 0; i < s->parts; ++i) { free(b->x[i]); free(b->w[i]); free(b->y[i]); }
}
static double macs(const Shape *s) {
  double m = 0;
  for (int i = 0; i < s->parts; ++i) m += (double)s->rows * s->k[i] * s->n[i];
  return m;
}
static void run(const Shape *s, Buffers *b) {
  for (int i = 0; i < s->parts; ++i)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, s->rows, s->n[i], s->k[i], 1.0f, b->x[i], s->k[i], b->w[i],
                s->k[i], 0.0f, b->y[i], s->n[i]);
}
static int cmp(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return x < y ? -1 : x > y;
}
static const Shape *find(const char *name) {
  for (int i = 0; i < kShapeCount; ++i)
    if (!strcmp(kShapes[i].name, name)) return &kShapes[i];
  fprintf(stderr, "unknown shape %s\n", name);
  exit(2);
}

int main(int argc, char **argv) {
  const char *threads = getenv("VECLIB_MAXIMUM_THREADS");
  if (argc >= 2 && !strcmp(argv[1], "loop")) {
    if (argc < 4) return 2;
    const Shape *s = find(argv[2]);
    const double seconds = atof(argv[3]);
    Buffers b = alloc(s);
    run(s, &b);
    run(s, &b);
    const double m = macs(s);
    printf("{\"mode\":\"loop\",\"shape\":\"%s\",\"threads\":\"%s\",\"macs\":%.0f}\n", s->name, threads ? threads : "default", m);
    const uint64_t end = now_ns() + (uint64_t)(seconds * 1e9);
    for (uint64_t i = 0;; ++i) {
      const uint64_t t0 = now_ns();
      if (t0 >= end) break;
      run(s, &b);
      const uint64_t t1 = now_ns();
      printf("%llu %llu %llu %.4f %.4e %.6f\n", (unsigned long long)i, (unsigned long long)t0, (unsigned long long)t1,
             (t1 - t0) / 1e6, m / ((t1 - t0) / 1e9), clock_gettime_nsec_np(CLOCK_REALTIME) / 1e9);
      fflush(stdout);
    }
    release(s, &b);
    return 0;
  }
  const int repeats = argc >= 3 ? atoi(argv[2]) : 25, warmup = argc >= 4 ? atoi(argv[3]) : 3;
  printf("[\n");
  for (int si = 0; si < kShapeCount; ++si) {
    const Shape *s = &kShapes[si];
    Buffers b = alloc(s);
    for (int i = 0; i < warmup; ++i) run(s, &b);
    double *ms = malloc(sizeof(double) * repeats);
    for (int i = 0; i < repeats; ++i) {
      const uint64_t t0 = now_ns();
      run(s, &b);
      ms[i] = (now_ns() - t0) / 1e6;
    }
    double sorted[4096];
    memcpy(sorted, ms, sizeof(double) * repeats);
    qsort(sorted, repeats, sizeof(double), cmp);
    const double median = repeats % 2 ? sorted[repeats / 2] : 0.5 * (sorted[repeats / 2 - 1] + sorted[repeats / 2]);
    const double m = macs(s);
    printf(" {\"shape\":\"%s\",\"rows\":%d,\"parts\":%d,\"threads\":\"%s\",\"macs\":%.0f,\"repeats\":%d,\"warmup\":%d,"
           "\"median_ms\":%.4f,\"min_ms\":%.4f,\"max_ms\":%.4f,\"p10_ms\":%.4f,\"p90_ms\":%.4f,\"mac_per_s\":%.4e,\"ms\":[",
           s->name, s->rows, s->parts, threads ? threads : "default", m, repeats, warmup, median, sorted[0],
           sorted[repeats - 1], sorted[repeats / 10], sorted[(repeats * 9) / 10], m / (median / 1e3));
    for (int i = 0; i < repeats; ++i) printf("%s%.4f", i ? "," : "", ms[i]);
    printf("]}%s\n", si + 1 < kShapeCount ? "," : "");
    fflush(stdout);
    free(ms);
    release(s, &b);
  }
  printf("]\n");
  return 0;
}
