// bf16gluf32check: frank_bf16_gemm_glu_f32 (tools/mkbf16gluf32.py) bit for bit against what ggml-cuda runs for a SwiGLU FFN with bf16 weights:
// hipblasGemmEx (bf16 x bf16 -> f32) for the gate and for the up weights, then the f32 GLU kernel silu(gate) * up with silu(x) = x / (1 + expf(-x)).
// usage: bf16gluf32check CO [F N K]   (F % 64 == 0, K % 32 == 0); the two weights lie apart, up after gate, then gate after up.  Outputs are
// compared bit for bit (NaN = NaN), and 2 KB around the output must stay as they were.  NAN=1: some inf / NaN operands.
// SECS=s: sustained time of both, alternating.  Written by Claude (AI), 2026-12-23.
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s: %s (line %d)\n", #x, hipGetErrorString(e_), __LINE__); exit(1); } } while (0)
__global__ void __launch_bounds__(256) glu_kernel(const float * g, const float * u, float * o, size_t n) {
    const size_t i = (size_t) blockIdx.x * 256 + threadIdx.x; if (i >= n) return;
    const float x = g[i]; o[i] = x / (1.0f + expf(-x)) * u[i];
}
struct args { float * out; void * r0; const uint16_t * a; const uint16_t * b; uint32_t gate_off, up_off; void * r1; uint32_t m, n, k, r2; };
static_assert(sizeof(args) == 64, "64 bytes");
static uint16_t bf(float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t) ((u + ((u >> 16) & 1) + 0x7fff) >> 16); }
int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: bf16gluf32check CO [F N K]\n"); return 2; }
    const int F = argc > 4 ? atoi(argv[2]) : 14336, N = argc > 4 ? atoi(argv[3]) : 2048, K = argc > 4 ? atoi(argv[4]) : 4096;
    if (F % 64 || K % 32) { fprintf(stderr, "F %% 64, K %% 32\n"); return 2; }
    const size_t w = (size_t) F * K, gap = 12352, no = (size_t) N * F, guard = 1024;   // elements
    std::vector<uint16_t> ha(2 * w + gap, 0x7fc0), hb((size_t) N * K);                    // NaN between the two weights
    std::mt19937 rng(5); std::vector<float> tab(1 << 16); std::normal_distribution<float> nd(0, 1); for (auto & v : tab) v = nd(rng);
    uint32_t s = 7; const float sc = 2.f / sqrtf((float) K);
    for (size_t i = 0; i < ha.size(); ++i) { s = s * 1664525u + 1013904223u; if (i < w || i >= w + gap) ha[i] = bf(tab[s >> 16] * sc); }
    for (auto & v : hb) { s = s * 1664525u + 1013904223u; v = bf(tab[s >> 16]); }
    if (getenv("NAN")) for (int i = 0; i < 20; ++i) { ha[rng() % w] = i % 2 ? 0x7f80 : 0xff80; hb[(size_t) (rng() % N) * K + rng() % K] = i % 2 ? 0x7f80 : 0x7fc0; }
    uint16_t * a, * b; float * g, * u, * o0, * o1;
    CHECK(hipMalloc(&a, ha.size() * 2)); CHECK(hipMalloc(&b, hb.size() * 2)); CHECK(hipMalloc(&g, no * 4)); CHECK(hipMalloc(&u, no * 4)); CHECK(hipMalloc(&o0, no * 4)); CHECK(hipMalloc(&o1, (no + guard) * 4));
    CHECK(hipMemcpy(a, ha.data(), ha.size() * 2, hipMemcpyHostToDevice)); CHECK(hipMemcpy(b, hb.data(), hb.size() * 2, hipMemcpyHostToDevice));
    hipblasHandle_t h; hipblasCreate(&h); const float one = 1, zero = 0; hipModule_t mod; hipFunction_t fn; CHECK(hipModuleLoad(&mod, argv[1])); CHECK(hipModuleGetFunction(&fn, mod, "frank_bf16_gemm_glu_f32"));
    const uint16_t * W[2] = { a, a + w + gap };   // W[ig] the gate weight, W[1 - ig] the up weight
    auto gemm = [&](const uint16_t * wt, float * d) { if (hipblasGemmEx(h, HIPBLAS_OP_T, HIPBLAS_OP_N, F, N, K, &one, wt, HIP_R_16BF, K, b, HIP_R_16BF, K, &zero, d, HIP_R_32F, F, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT) != HIPBLAS_STATUS_SUCCESS) exit(1); };
    auto sep = [&](int ig) { gemm(W[ig], g); gemm(W[1 - ig], u); glu_kernel<<<(unsigned) ((no + 255) / 256), 256>>>(g, u, o0, no); };
    auto fused = [&](int ig) { args x{o1 + guard / 2, nullptr, a, b, (uint32_t) ((const char *) W[ig] - (const char *) a), (uint32_t) ((const char *) W[1 - ig] - (const char *) a), nullptr, (uint32_t) 2 * F, (uint32_t) N, (uint32_t) K, 0};
        size_t sz = sizeof(x); void * cfg[] = { HIP_LAUNCH_PARAM_BUFFER_POINTER, &x, HIP_LAUNCH_PARAM_BUFFER_SIZE, &sz, HIP_LAUNCH_PARAM_END };
        CHECK(hipModuleLaunchKernel(fn, (unsigned) ((F / 64) * ((N + 127) / 128)), 1, 1, 128, 1, 1, 0, 0, nullptr, cfg)); };
    size_t tot = 0; std::vector<uint32_t> r0(no), r1(no + guard);
    for (int ig = 0; ig < 2; ++ig) {
        CHECK(hipMemset(o1, 0x5a, (no + guard) * 4)); sep(ig); fused(ig); CHECK(hipDeviceSynchronize());
        CHECK(hipMemcpy(r0.data(), o0, no * 4, hipMemcpyDeviceToHost)); CHECK(hipMemcpy(r1.data(), o1, (no + guard) * 4, hipMemcpyDeviceToHost));
        size_t bad = 0, nans = 0, gb = 0, first = 0; for (size_t i = 0; i < no; ++i) { const uint32_t p = r0[i], q = r1[guard / 2 + i]; const bool np = (p & 0x7fffffff) > 0x7f800000, nq = (q & 0x7fffffff) > 0x7f800000; nans += np; if (p != q && !(np && nq) && !bad++) first = i; }
        for (size_t i = 0; i < guard / 2; ++i) gb += (r1[i] != 0x5a5a5a5a) + (r1[guard / 2 + no + i] != 0x5a5a5a5a);
        printf("F %5d N %5d K %5d %s: %zu of %zu differ, %zu NaN, %zu guard words written", F, N, K, ig ? "gate after up" : "up after gate", bad, no, nans, gb);
        if (bad) printf("; first token %zu channel %zu %08x %08x", first / F, first % F, r0[first], r1[guard / 2 + first]);
        printf("\n"); tot += bad + gb;
    }
    if (getenv("SECS")) { const double secs = atof(getenv("SECS"));
        auto t = [&](auto f) { int n = 0; CHECK(hipDeviceSynchronize()); const auto t0 = std::chrono::steady_clock::now(); double e; do { for (int i = 0; i < 8; ++i) f(); CHECK(hipDeviceSynchronize()); n += 8; e = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); } while (e < secs); return 1e3 * e / n; };
        t([&] { sep(0); }); for (int r = 0; r < 2; ++r) { const double s1 = t([&] { sep(0); }), f1 = t([&] { fused(0); }), f2 = t([&] { fused(0); }), s2 = t([&] { sep(0); }); printf("   two GEMMs + GLU %.3f / %.3f ms, fused %.3f / %.3f ms (%+.1f %%)\n", s1, s2, f1, f2, 100 * ((f1 + f2) / (s1 + s2) - 1)); } }
    return tot ? 1 : 0;
}
