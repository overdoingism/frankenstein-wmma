// bf16glucheck: frank_bf16_gemm_glu (tools/mkbf16glu.py) bit for bit against hipBLASLt's bf16 GEMM (solution index IDX, default 107350 =
// logic solution 540 on hipBLASLt 100401) followed by a SwiGLU kernel written as PyTorch computes silu(gate).mul_(up) in bf16.
// usage: bf16glucheck CO [M N K]     random operands (NAN=1: some rows with inf / NaN)
//        bf16glucheck CO all          every one of the 65,536 bf16 values as the gate, through the GEMM (A[c][0] = the value, B[n][0] = 1)
//        SECS=s: sustained timing after the check, alternating GEMM + GLU (two kernels), GEMM alone and the fused kernel, s seconds each, 3 rounds
// The reference reads the rows of A interleaved as the fused kernel pairs them (16 gate rows, their 16 up rows, ...): hipBLASLt's kernel starts
// its sum over K at a block that depends on the row's workgroup (StaggerU), so a gate row and its up row, F rows apart, are summed in different
// K orders by hipBLASLt on the plain layout and in one order here.  Interleaved, both use the same order and the bits must be equal.  The second
// line compares with hipBLASLt on the plain layout: how many outputs differ, and (for up to 64 tokens) both errors against the exact f64 sums.
// NaN = NaN counts as equal (the payload is not compared).  Written by Claude (AI), 2026-12-23.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s: %s (line %d)\n", #x, hipGetErrorString(e_), __LINE__); exit(1); } } while (0)
#define CHECKB(x) do { hipblasStatus_t s_ = (x); if (s_ != HIPBLAS_STATUS_SUCCESS) { fprintf(stderr, "%s: status %d (line %d)\n", #x, (int) s_, __LINE__); exit(1); } } while (0)

static __device__ __forceinline__ uint32_t swiglu2(uint32_t g2, uint32_t u2) {
    uint32_t out = 0;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const float x = __uint_as_float((g2 >> (16 * h)) << 16), up = __uint_as_float((u2 >> (16 * h)) << 16);
        const float s = x / (1.0f + ::exp(-x));
        const float p = __bfloat162float(__float2bfloat16(s)) * up;
        out |= (uint32_t) __bfloat16_as_ushort(__float2bfloat16(p)) << (16 * h);
    }
    return out;
}
// y [N][2F] with its columns interleaved in groups of 16 -> the plain order
__global__ void __launch_bounds__(256) deinterleave(const uint16_t * x, uint16_t * y, uint32_t M, size_t total) {
    const size_t i = (size_t) blockIdx.x * 256 + threadIdx.x; if (i >= total) return;
    const size_t n = i / M; const uint32_t m = (uint32_t) (i - n * M), q = m / 32, r = m % 32;
    y[n * M + (r < 16 ? 16 * q + r : M / 2 + 16 * q + r - 16)] = x[i];
}
__global__ void __launch_bounds__(256) glu_kernel(const uint16_t * __restrict__ x, uint16_t * __restrict__ y, uint32_t F, uint32_t total) {
    const uint32_t i = blockIdx.x * 256 + threadIdx.x; if (i >= total) return;
    const uint32_t nv = F / 8, r = i / nv, c = (i - r * nv) * 8;
    const uint16_t * row = x + (size_t) r * 2 * F;
    const uint4 g = *(const uint4 *) (row + c), u = *(const uint4 *) (row + F + c);
    uint4 o; o.x = swiglu2(g.x, u.x); o.y = swiglu2(g.y, u.y); o.z = swiglu2(g.z, u.z); o.w = swiglu2(g.w, u.w);
    *(uint4 *) (y + (size_t) r * F + c) = o;
}
struct args { uint16_t * out; void * r0; const uint16_t * a; const uint16_t * b; void * r1; void * r2; uint32_t m, n, k, r3; };
static_assert(sizeof(args) == 64, "64 bytes");
static uint16_t bf(float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t) ((u + ((u >> 16) & 1) + 0x7fff) >> 16); }

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: bf16glucheck CO [M N K | all]\n"); return 2; }
    const bool all = argc > 2 && !strcmp(argv[2], "all");
    const int M = all ? 131072 : argc > 4 ? atoi(argv[2]) : 28672, N = all ? 9 : argc > 4 ? atoi(argv[3]) : 15041, K = all ? 192 : argc > 4 ? atoi(argv[4]) : 5376, F = M / 2;
    const int idx = getenv("IDX") ? atoi(getenv("IDX")) : 107350;
    if (M % 32 || K % 64) { fprintf(stderr, "M %% 32, K %% 64\n"); return 2; }
    std::vector<uint16_t> ha((size_t) M * K), hb((size_t) N * K);
    std::mt19937 rng(77);
    if (all) {
        for (int c = 0; c < F; ++c) { ha[(size_t) c * K] = (uint16_t) c; ha[(size_t) (F + c) * K + 1] = (uint16_t) rng(); }
        for (int n = 0; n < N; ++n) { hb[(size_t) n * K] = bf(1); hb[(size_t) n * K + 1] = bf(n == 0 ? 1.f : (float) (1 << (n % 4)) * 0.75f); }
    } else {   // sums of about N(0, 4): the gates mostly in silu's curved part
        std::vector<float> tab(1 << 16); std::normal_distribution<float> nd(0, 1); for (auto & v : tab) v = nd(rng);
        const float sc = 2.f / sqrtf((float) K); uint32_t s = 1;
        for (auto & v : ha) { s = s * 1664525u + 1013904223u; v = bf(tab[s >> 16] * sc); }
        for (auto & v : hb) { s = s * 1664525u + 1013904223u; v = bf(tab[s >> 16]); }
        if (getenv("NAN")) for (int i = 0; i < 24; ++i) { ha[(size_t) (rng() % M) * K + rng() % K] = i % 3 == 0 ? 0x7fff : i % 3 == 1 ? 0x7f80 : 0xff80; hb[(size_t) (rng() % N) * K + rng() % K] = i % 2 ? 0x7f80 : 0xffc0; }
    }
    // interleaved copy of A for the reference
    std::vector<uint16_t> hi(ha.size()); for (int m = 0; m < M; ++m) { const int q = m / 32, r = m % 32, src = r < 16 ? 16 * q + r : F + 16 * q + r - 16; memcpy(&hi[(size_t) m * K], &ha[(size_t) src * K], (size_t) K * 2); }
    uint16_t * ai; CHECK(hipMalloc(&ai, hi.size() * 2)); CHECK(hipMemcpy(ai, hi.data(), hi.size() * 2, hipMemcpyHostToDevice));
    uint16_t * a, * b, * y, * o0, * o1; const size_t no = (size_t) N * F, guard = 4096;
    CHECK(hipMalloc(&a, ha.size() * 2)); CHECK(hipMalloc(&b, hb.size() * 2)); CHECK(hipMalloc(&y, no * 4)); CHECK(hipMalloc(&o0, no * 2)); CHECK(hipMalloc(&o1, no * 2 + 2 * guard));
    CHECK(hipMemcpy(a, ha.data(), ha.size() * 2, hipMemcpyHostToDevice)); CHECK(hipMemcpy(b, hb.data(), hb.size() * 2, hipMemcpyHostToDevice));
    CHECK(hipMemset(o1, 0x5a, no * 2 + 2 * guard)); uint16_t * out = o1 + guard / 2;

    hipblasLtHandle_t h; CHECKB(hipblasLtCreate(&h)); hipblasLtMatmulDesc_t desc; hipblasLtMatrixLayout_t la, lb, lc; CHECKB(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F));
    const hipblasOperation_t ta = HIPBLAS_OP_T, tb = HIPBLAS_OP_N;
    CHECKB(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta))); CHECKB(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    CHECKB(hipblasLtMatrixLayoutCreate(&la, HIP_R_16BF, K, M, K)); CHECKB(hipblasLtMatrixLayoutCreate(&lb, HIP_R_16BF, K, N, K)); CHECKB(hipblasLtMatrixLayoutCreate(&lc, HIP_R_16BF, M, N, M));
    const size_t ws = 128ull << 20; hipblasLtMatmulPreference_t pref; CHECKB(hipblasLtMatmulPreferenceCreate(&pref)); CHECKB(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
    static hipblasLtMatmulHeuristicResult_t res[1024]; int nres = 0; CHECKB(hipblasLtMatmulAlgoGetHeuristic(h, desc, la, lb, lc, lc, pref, 1024, res, &nres));
    int bi = -1; for (int i = 0; i < nres; ++i) if (hipblaslt_ext::getIndexFromAlgo(res[i].algo) == idx) { bi = i; break; }
    const bool offered = bi >= 0; if (!offered) bi = 0;
    void * wsp = nullptr; if (res[bi].workspaceSize) CHECK(hipMalloc(&wsp, res[bi].workspaceSize));
    hipModule_t mod; hipFunction_t fn; CHECK(hipModuleLoad(&mod, argv[1])); CHECK(hipModuleGetFunction(&fn, mod, "frank_bf16_gemm_glu"));
    const float one = 1, zero = 0; const uint32_t total = (uint32_t) (no / 8);
    auto gemmi = [&](uint16_t * d) { CHECKB(hipblasLtMatmul(h, desc, &one, ai, la, b, lb, &zero, d, lc, d, lc, &res[bi].algo, wsp, res[bi].workspaceSize, 0)); };
    auto gemm = [&] { CHECKB(hipblasLtMatmul(h, desc, &one, a, la, b, lb, &zero, y, lc, y, lc, &res[bi].algo, wsp, res[bi].workspaceSize, 0)); };
    auto glu = [&] { glu_kernel<<<(total + 255) / 256, 256>>>(y, o0, (uint32_t) F, total); };
    auto fused = [&] { args x{out, nullptr, a, b, nullptr, nullptr, (uint32_t) M, (uint32_t) N, (uint32_t) K, 0}; size_t sz = sizeof(x);
        void * cfg[] = { HIP_LAUNCH_PARAM_BUFFER_POINTER, &x, HIP_LAUNCH_PARAM_BUFFER_SIZE, &sz, HIP_LAUNCH_PARAM_END };
        CHECK(hipModuleLaunchKernel(fn, (unsigned) (((M + 95) / 96) * ((N + 127) / 128)), 1, 1, 128, 1, 1, 0, 0, nullptr, cfg)); };
    uint16_t * yi; CHECK(hipMalloc(&yi, no * 4)); gemmi(yi); deinterleave<<<(unsigned) ((no * 2 + 255) / 256), 256>>>(yi, y, (uint32_t) M, no * 2); glu(); fused(); CHECK(hipDeviceSynchronize()); CHECK(hipFree(yi));
    std::vector<uint16_t> r0(no), r1(no + guard); CHECK(hipMemcpy(r0.data(), o0, no * 2, hipMemcpyDeviceToHost)); CHECK(hipMemcpy(r1.data(), o1, no * 2 + 2 * guard, hipMemcpyDeviceToHost));
    size_t bad = 0, nans = 0, first = 0, gb = 0;
    for (size_t i = 0; i < no; ++i) { const uint16_t p = r0[i], q = r1[guard / 2 + i]; const bool np = (p & 0x7fff) > 0x7f80, nq = (q & 0x7fff) > 0x7f80; nans += np; if (p != q && !(np && nq)) { if (!bad++) first = i; } }
    for (size_t i = 0; i < guard / 2; ++i) gb += (r1[i] != 0x5a5a) + (r1[guard / 2 + no + i] != 0x5a5a);
    printf("M %6d N %6d K %5d index %d%s: %zu of %zu differ, %zu NaN, %zu guard words written", M, N, K, hipblaslt_ext::getIndexFromAlgo(res[bi].algo), offered ? "" : " (IDX not offered: the heuristic's first)", bad, no, nans, gb);
    if (bad) printf("; first: token %zu channel %zu ref %04x got %04x", first / F, first % F, r0[first], r1[guard / 2 + first]);
    printf("\n");
    if (!all && !getenv("NAN")) {   // against hipBLASLt on the plain layout
        gemm(); glu(); CHECK(hipDeviceSynchronize()); std::vector<uint16_t> rp(no); CHECK(hipMemcpy(rp.data(), o0, no * 2, hipMemcpyDeviceToHost));
        auto f = [](uint16_t v) { const uint32_t u = (uint32_t) v << 16; float x; memcpy(&x, &u, 4); return (double) x; };
        size_t df = 0; for (size_t i = 0; i < no; ++i) df += rp[i] != r1[guard / 2 + i];
        double ep = 0, ef = 0, nrm = 0; const int nt = std::min(N, 16), cs = std::max(1, F / 2048);
        for (int n = 0; n < nt; ++n) for (int c = 0; c < F; c += cs) { double sg = 0, su = 0; for (int k = 0; k < K; ++k) { const double x = f(hb[(size_t) n * K + k]); sg += f(ha[(size_t) c * K + k]) * x; su += f(ha[(size_t) (F + c) * K + k]) * x; }
            const double e = sg / (1 + ::exp(-sg)) * su, p = f(rp[(size_t) n * F + c]) - e, q = f(r1[guard / 2 + (size_t) n * F + c]) - e; ep += p * p; ef += q * q; nrm += e * e; }
        printf("   against the plain layout: %zu of %zu differ (%.4f %%); relative rms error to the exact result: hipBLASLt + GLU %.6e, fused %.6e\n", df, no, 100.0 * df / no, sqrt(ep / nrm), sqrt(ef / nrm));
    }
    if (getenv("SECS")) {
        const double secs = atof(getenv("SECS"));
        auto timed = [&](auto f) { int n = 0; CHECK(hipDeviceSynchronize()); const auto t0 = std::chrono::steady_clock::now(); double el; do { for (int i = 0; i < 4; ++i) f(); CHECK(hipDeviceSynchronize()); n += 4; el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); } while (el < secs); return 1e3 * el / n; };
        timed([&] { gemm(); });
        for (int rd = 0; rd < 3; ++rd) { const double g2 = timed([&] { gemm(); glu(); }), f1 = timed(fused), g1 = timed(gemm), f2 = timed(fused), g3 = timed([&] { gemm(); glu(); });
            printf("   GEMM + GLU %.3f / %.3f ms, GEMM alone %.3f, fused %.3f / %.3f ms (%+.2f %% against GEMM + GLU)\n", g2, g3, g1, f1, f2, 100 * ((f1 + f2) / (g2 + g3) - 1)); }
    }
    return bad || gb ? 1 : 0;
}
