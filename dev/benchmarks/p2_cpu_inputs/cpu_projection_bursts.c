// Estimate the critical path of one CPU row share, including BF16 conversion.
// Build with clang -O3 -framework Accelerate. Use VECLIB_MAXIMUM_THREADS=2.
#define ACCELERATE_NEW_LAPACK 1
#include <Accelerate/Accelerate.h>
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { input_width = 2048, trials = 30, warmup = 3 };
static uint64_t now(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

static void *allocate(size_t count, size_t bytes) {
    void *mem = calloc(count, bytes);
    if (!mem) { perror("calloc"); exit(1); }
    return mem;
}
static uint16_t to_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof bits);
    return (uint16_t)((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}
static float from_bf16(uint16_t value) {
    uint32_t bits = (uint32_t)value << 16;
    float result;
    memcpy(&result, &bits, sizeof result);
    return result;
}
static float sample(uint32_t *seed) {
    *seed = *seed * 1664525u + 1013904223u;
    return ((float)(*seed >> 8) / 16777216.0f - 0.5f) * 0.125f;
}
int main(int argc, char **argv) {
    if (argc != 3) { fprintf(stderr, "usage: cpu_projection_bursts rows outputs\n"); return 2; }
    const int rows = atoi(argv[1]), outputs = atoi(argv[2]);
    if (rows < 64 || rows > 320 || rows % 64 || (outputs != 9216 && outputs != 12544)) return 2;
    const size_t nx = (size_t)rows * input_width, nw = (size_t)outputs * input_width, ny = (size_t)rows * outputs;
    uint16_t *input = allocate(nx, sizeof(*input)), *output = allocate(ny, sizeof(*output));
    float *x = allocate(nx, sizeof(*x)), *weights = allocate(nw, sizeof(*weights)), *y = allocate(ny, sizeof(*y));
    uint32_t seed = 1;
    for (size_t i = 0; i < nx; ++i) input[i] = to_bf16(sample(&seed));
    for (size_t i = 0; i < nw; ++i) weights[i] = (float)(_Float16)sample(&seed);
    printf("rows,outputs,trial,wake_ns,start_ns,packed_ns,gemm_ns,end_ns,checksum\n");
    for (int i = -warmup; i < trials; ++i) {
        struct timespec delay = {0, 39000000};
        const uint64_t wake = now() + delay.tv_nsec;
        while (nanosleep(&delay, &delay) == -1 && errno == EINTR) {}
        const uint64_t start = now();
        for (size_t j = 0; j < nx; ++j) x[j] = from_bf16(input[j]);
        const uint64_t packed = now();
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, outputs, input_width,
                    1.0f, x, input_width, weights, input_width, 0.0f, y, outputs);
        const uint64_t gemm = now();
        for (size_t j = 0; j < ny; ++j) output[j] = to_bf16(y[j]);
        const uint64_t end = now();
        // Touch every page after the interval so the compiler cannot discard conversion stores.
        uint64_t checksum = 0;
        for (size_t j = 0; j < ny; ++j) checksum += output[j];
        printf("%d,%d,%d,%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 "\n",
               rows, outputs, i, wake, start, packed, gemm, end, checksum);
    }
    free(input); free(output); free(x); free(weights); free(y);
    return 0;
}
