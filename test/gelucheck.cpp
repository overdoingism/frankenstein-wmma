// gelucheck: frank_v2_geglu (tools/mkv1.py --frag --glu --gelu) bit for bit against what it replaces: frank_v2 over the same interleaved
// weight rows, then a GLU kernel with ggml-cuda's op_gelu (0.5 x (1 + tanhf(sqrt(2/pi) x (1 + 0.044715 x x))), the compiler's tanhf) and
// the channel amax.
// usage: gelucheck GEGLU.co V2.co F N K     random operands (F % 64 == 0, K % 64 == 0, any N)
//        gelucheck GEGLU.co V2.co all       every one of the 2^32 floats as the gate (K = 64, one column of ones, the value in alpha)
// Written by Claude (AI), 2026-12-25.
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "../host/frank_wmma.h"
#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(1); } } while (0)

static __device__ __forceinline__ float op_gelu(float x) { return 0.5f * x * (1.0f + tanhf(0.79788456080286535587989211986876f * x * (1.0f + 0.044715f * x * x))); }
// y: N rows of 2F (4q + j gate, 4q + 2 + j up of channel 2q + j)
__global__ void glu_ref(const float * __restrict__ y, float * __restrict__ out, unsigned int * __restrict__ cb, int F, int N) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) N * F) return;
    const int n = i / F, c = i % F, q = c / 2, j = c % 2;
    const float v = op_gelu(y[(size_t) n * 2 * F + 4 * q + j]) * y[(size_t) n * 2 * F + 4 * q + 2 + j];
    out[i] = v;
    atomicMax(cb + c, __float_as_uint(fabsf(v)));
}
__global__ void count_diff(const uint32_t * __restrict__ a, const uint32_t * __restrict__ b, size_t n, uint32_t * __restrict__ cnt) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || a[i] == b[i]) return;
    const bool na = (a[i] & 0x7fffffffu) > 0x7f800000u, nb = (b[i] & 0x7fffffffu) > 0x7f800000u;
    if (na && nb) return;   // NaN either way
    if (atomicAdd(cnt, 1u) == 0) { cnt[1] = (uint32_t) i; cnt[2] = a[i]; cnt[3] = b[i]; }
}
__global__ void fill_all(float * al, uint32_t base, int F) {   // gate rows: the floats base + channel; up rows: 1
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= 2 * F) return;
    al[r] = (r & 3) < 2 ? __uint_as_float(base + (uint32_t) (2 * (r >> 2) + (r & 3))) : 1.0f;
}
struct args { float * d; const float * c; const uint8_t * a, * b; const float * al, * sb; uint32_t m, n, k; float beta; };

int main(int argc, char ** argv) {
    const bool all = argc == 4 && !strcmp(argv[3], "all");
    if (!all && argc != 6) { fprintf(stderr, "usage: gelucheck GEGLU.co V2.co F N K | all\n"); return 2; }
    const int F = all ? 1 << 20 : atoi(argv[3]), N = all ? 1 : atoi(argv[4]), K = all ? 64 : atoi(argv[5]), M = 2 * F;
    if (F % 64 || K % 64) { fprintf(stderr, "F and K: multiples of 64\n"); return 2; }
    hipModule_t mg, mv; hipFunction_t fg, fv;
    CHECK(hipModuleLoad(&mg, argv[1])); CHECK(hipModuleGetFunction(&fg, mg, "frank_fp8_gemm"));
    CHECK(hipModuleLoad(&mv, argv[2])); CHECK(hipModuleGetFunction(&fv, mv, "frank_fp8_gemm"));
    const size_t np = (N + 63) / 64 * 64, no = (size_t) F * N;
    std::vector<uint8_t> A((size_t) M * K), B(np * K);
    std::vector<float> al(M), sb(N, 1.0f);
    std::mt19937 rng(7);
    if (all) {
        for (int r = 0; r < M; ++r) A[frank_frag_offset(r, 0, K)] = 0x38;   // fp8 1.0
        B[frank_frag_offset(0, 0, K)] = 0x38;
    } else {
        auto rnd = [&] { uint8_t v; do v = (uint8_t) rng(); while ((v & 0x7f) == 0x7f || (v & 0x7f) > 0x50); return v; };
        for (auto & v : A) v = rnd();
        for (int n = 0; n < N; ++n) for (int k = 0; k < K; ++k) B[frank_frag_offset(n, k, K)] = rnd();
        for (auto & v : al) v = ldexpf(1.0f + (rng() & 0xffff) / 65536.0f, -(int) (rng() % 6) - 4);
        for (auto & v : sb) v = ldexpf(1.0f, -(int) (rng() % 5));
    }
    auto dev = [&](size_t n) { void * p; CHECK(hipMalloc(&p, n)); return p; };
    uint8_t * dA = (uint8_t *) dev(A.size()), * dB = (uint8_t *) dev(B.size());
    float * dal = (float *) dev(M * 4), * dsb = (float *) dev(N * 4), * y = (float *) dev(no * 8), * o0 = (float *) dev(no * 4), * o1 = (float *) dev(no * 4 + 4096);
    uint32_t * c0 = (uint32_t *) dev(F * 4), * c1 = (uint32_t *) dev(F * 4), * cnt = (uint32_t *) dev(32);
    CHECK(hipMemcpy(dA, A.data(), A.size(), hipMemcpyHostToDevice)); CHECK(hipMemcpy(dB, B.data(), B.size(), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(dal, al.data(), M * 4, hipMemcpyHostToDevice)); CHECK(hipMemcpy(dsb, sb.data(), N * 4, hipMemcpyHostToDevice));
    CHECK(hipMemset(cnt, 0, 32)); CHECK(hipMemset(o1 + no, 0x5a, 4096));
    auto run = [&](hipFunction_t f, float * d, const uint32_t * c) {
        args a = { d, (const float *) c, dA, dB, dal, dsb, (uint32_t) M, (uint32_t) N, (uint32_t) K, 0.0f }; size_t sz = sizeof(a);
        void * cfg[] = { HIP_LAUNCH_PARAM_BUFFER_POINTER, &a, HIP_LAUNCH_PARAM_BUFFER_SIZE, &sz, HIP_LAUNCH_PARAM_END };
        CHECK(hipModuleLaunchKernel(f, (M / 128) * ((N + 127) / 128), 1, 1, 128, 1, 1, 0, nullptr, nullptr, cfg));
    };
    const uint64_t rounds = all ? (1ull << 32) / F : 1;
    uint32_t h[8]; uint64_t bad = 0;
    for (uint64_t r = 0; r < rounds; ++r) {
        if (all) fill_all<<<(M + 255) / 256, 256>>>(dal, (uint32_t) (r * F), F);
        CHECK(hipMemsetAsync(c0, 0, F * 4)); CHECK(hipMemsetAsync(c1, 0, F * 4)); CHECK(hipMemsetAsync(o1, 0xff, no * 4));
        run(fv, y, nullptr);
        glu_ref<<<(unsigned) ((no + 255) / 256), 256>>>(y, o0, c0, F, N);
        run(fg, o1, c1);
        count_diff<<<(unsigned) ((no + 255) / 256), 256>>>((uint32_t *) o0, (uint32_t *) o1, no, cnt);
        if (!all) count_diff<<<(F + 255) / 256, 256>>>(c0, c1, F, cnt + 4);   // (all: inf / NaN gates, whose amax the two fold differently)
        if (r % 256 == 255 || r + 1 == rounds) {
            CHECK(hipMemcpy(h, cnt, 32, hipMemcpyDeviceToHost));
            if (h[0] && !bad) printf("  first difference at value %u of round <= %llu: reference %08x, fused %08x\n", h[1], (unsigned long long) r, h[2], h[3]);
            bad = h[0];
        }
    }
    std::vector<uint8_t> g(4096); CHECK(hipMemcpy(g.data(), o1 + no, 4096, hipMemcpyDeviceToHost));
    bool guard = true; for (uint8_t v : g) guard &= v == 0x5a;
    const bool ok = !bad && !h[4] && guard;
    printf("%s F %d N %d K %d: %llu of %llu outputs, %u channel amax differ%s -> %s\n", all ? "every float as the gate," : "random,", F, N, K,
           (unsigned long long) bad, (unsigned long long) (rounds * no), h[4], guard ? "" : ", WRITES BEYOND THE OUTPUT", ok ? "bit-identical" : "MISMATCH");
    return ok ? 0 : 1;
}
