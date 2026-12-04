// gsucheck: hipBLASLt's split-K ("GlobalSplitU", multiple-buffer, not coalesced) fp8 GEMM reproduced with v2 (frank_v2.co, the
// fragment layout) and a combine step, bit for bit.  The hypothesis checked here:
//   - hipBLASLt splits K into GSU slices interleaved by the depth (64 bytes): slice g reads the K blocks g, g + GSU, g + 2 GSU, ...
//     (TensileLite GSUC0: gsuOffset = DepthU * GSUSumIdx); numIter = K / 64 is divided as quotient + 1 for the first `remainder`
//     slices;
//   - each slice is the same kernel run over its own blocks (StaggerU from the slice's own loop count), writing its raw sums;
//   - the post kernel (KernelWriterConversion): acc = 0; acc += P[0]; ... acc += P[GSU-1]; acc *= alpha * scaleA * scaleB
//     (= scale_b here); acc *= alpha_vec[m]; (+ beta * C).
// So: per slice, v2 over a copy of A and B holding only that slice's K blocks (alpha_vec 1, scale_b 1, beta 0: the raw sums), then
// the combine on the host.  GSU: $GSU, else hipBLASLt's auto rule min(floor(K / 64 / 3), floor(32 / workgroups)).
// GSUCO=<code object> (tools/mkvar.py --gsu, e.g. build/frank_v2_gsu.co): instead of per-slice copies and launches, that kernel in
// one launch over tiles x slices, on the whole A and B in the fragment layout, writing slice g's raw sums at D + g M N.
// usage: gsucheck CO M N K   env IDX (default 131364)            (written by Claude (AI), 2026-12-04)
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s: %s (line %d)\n", #x, hipGetErrorString(e_), __LINE__); exit(1); } } while (0)
#define CHECKB(x) do { hipblasStatus_t s_ = (x); if (s_ != HIPBLAS_STATUS_SUCCESS) { fprintf(stderr, "%s: status %d (line %d)\n", #x, (int) s_, __LINE__); exit(1); } } while (0)

struct ext_args { float * d; const float * c; const uint8_t * a; const uint8_t * b; const float * alpha_vec; const float * scale_b;
                  uint32_t m, n, k; float beta; };
static_assert(sizeof(ext_args) == 64, "our layout is 64 bytes");

static std::vector<uint8_t> to_frag(const std::vector<uint8_t> & src, const int R, const int K) {
    const int Rp = (R + 63) / 64 * 64, KB = K / 64;
    std::vector<uint8_t> dst((size_t) Rp * K, 0);
    for (int g = 0; g < Rp / 64; ++g) for (int b = 0; b < KB; ++b) for (int h = 0; h < 2; ++h) for (int j = 0; j < 4; ++j)
        for (int l = 0; l < 32; ++l) {
            const int row = 64 * g + 4 * (l % 16) + j;
            if (row >= R) continue;
            const size_t d = (((size_t) g * KB + b) * 8 + 4 * h + j) * 512 + 16 * l;
            const size_t o = (size_t) row * K + 64 * b + 32 * h + 16 * (l / 16);
            memcpy(&dst[d], &src[o], 16);
        }
    return dst;
}
static uint8_t rand_e4m3(std::mt19937 & rng) {
    const uint32_t r = rng();
    const uint32_t e = 4 + (r % 7), m = (r >> 8) & 7, s = (r >> 16) & 1;
    return (uint8_t) ((s << 7) | (e << 3) | m);
}
// rows R of K bytes -> rows R of 64 * blocks.size() bytes holding the listed 64-byte K blocks in that order
static std::vector<uint8_t> pick_blocks(const std::vector<uint8_t> & src, const int R, const int K, const std::vector<int> & blocks) {
    const int Ks = 64 * (int) blocks.size();
    std::vector<uint8_t> dst((size_t) R * Ks);
    for (int r = 0; r < R; ++r) for (size_t i = 0; i < blocks.size(); ++i) memcpy(&dst[(size_t) r * Ks + 64 * i], &src[(size_t) r * K + 64 * blocks[i]], 64);
    return dst;
}

int main(int argc, char ** argv) {
    if (argc < 5) { fprintf(stderr, "usage: gsucheck CO M N K\n"); return 2; }
    const char * co = argv[1];
    const int M = atoi(argv[2]), N = atoi(argv[3]), K = atoi(argv[4]);
    if (K % 64) { fprintf(stderr, "K %% 64 != 0\n"); return 2; }
    const int want_idx = getenv("IDX") ? atoi(getenv("IDX")) : 131364;
    const int wgs = ((M + 127) / 128) * ((N + 127) / 128);
    int gsu = std::min(std::max(1, K / 64 / 3), std::max(1, 32 / std::max(1, wgs)));
    if (getenv("GSU")) gsu = atoi(getenv("GSU"));

    std::mt19937 rng(getenv("SEED") ? atoi(getenv("SEED")) : 1234);
    std::vector<uint8_t> ha((size_t) M * K), hb((size_t) N * K);
    for (auto & v : ha) v = rand_e4m3(rng);
    for (auto & v : hb) v = rand_e4m3(rng);
    std::vector<float> hav(M), hc((size_t) M * N);
    std::uniform_real_distribution<float> u(0.01f, 1.f), uc(-100.f, 100.f);
    for (auto & v : hav) v = u(rng);
    for (auto & v : hc) v = uc(rng);
    const float hsb = 0.37f, one = 1.f;
    const std::vector<float> ones(M, 1.f);

    uint8_t * a; uint8_t * b; float * av; float * sb; float * c; float * d0; float * p; float * av1; float * sb1;
    CHECK(hipMalloc(&a, ha.size())); CHECK(hipMalloc(&b, hb.size())); CHECK(hipMalloc(&av, M * 4)); CHECK(hipMalloc(&sb, 4));
    CHECK(hipMalloc(&av1, M * 4)); CHECK(hipMalloc(&sb1, 4));
    CHECK(hipMalloc(&c, hc.size() * 4)); CHECK(hipMalloc(&d0, hc.size() * 4)); CHECK(hipMalloc(&p, hc.size() * 4));
    CHECK(hipMemcpy(a, ha.data(), ha.size(), hipMemcpyHostToDevice)); CHECK(hipMemcpy(b, hb.data(), hb.size(), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(av, hav.data(), M * 4, hipMemcpyHostToDevice)); CHECK(hipMemcpy(sb, &hsb, 4, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(av1, ones.data(), M * 4, hipMemcpyHostToDevice)); CHECK(hipMemcpy(sb1, &one, 4, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(c, hc.data(), hc.size() * 4, hipMemcpyHostToDevice));

    hipblasLtHandle_t h; CHECKB(hipblasLtCreate(&h));
    hipblasLtMatmulDesc_t desc; hipblasLtMatrixLayout_t la, lb, lc;
    CHECKB(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F));
    const hipblasOperation_t ta = HIPBLAS_OP_T, tb = HIPBLAS_OP_N;
    const hipblasLtPointerMode_t pm = HIPBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_HOST;
    CHECKB(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    CHECKB(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    CHECKB(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_POINTER_MODE, &pm, sizeof(pm)));
    CHECKB(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sb, sizeof(sb)));
    CHECKB(hipblasLtMatrixLayoutCreate(&la, HIP_R_8F_E4M3, K, M, K));
    CHECKB(hipblasLtMatrixLayoutCreate(&lb, HIP_R_8F_E4M3, K, N, K));
    CHECKB(hipblasLtMatrixLayoutCreate(&lc, HIP_R_32F, M, N, M));
    const size_t ws_max = 64ull << 20; void * ws; CHECK(hipMalloc(&ws, ws_max));
    hipblasLtMatmulPreference_t pref; CHECKB(hipblasLtMatmulPreferenceCreate(&pref));
    CHECKB(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_max, sizeof(ws_max)));
    hipblasLtMatmulHeuristicResult_t res[64]; int nres = 0;
    CHECKB(hipblasLtMatmulAlgoGetHeuristic(h, desc, la, lb, lc, lc, pref, 64, res, &nres));
    int bi = -1;
    for (int i = 0; i < nres; ++i) if (hipblaslt_ext::getIndexFromAlgo(res[i].algo) == want_idx) { bi = i; break; }
    if (bi < 0) { printf("# M %d N %d K %d: solution %d not offered\n", M, N, K, want_idx); return 3; }

    hipModule_t mod; hipFunction_t fn;
    CHECK(hipModuleLoad(&mod, co)); CHECK(hipModuleGetFunction(&fn, mod, "frank_fp8_gemm"));

    const int nIter = K / 64, q = nIter / gsu, r = nIter % gsu;
    std::vector<float> acc((size_t) M * N, 0.f), part((size_t) M * N);
    if (getenv("GSUCO")) {   // one launch of the split kernel
        hipModule_t gmod; hipFunction_t gfn;
        CHECK(hipModuleLoad(&gmod, getenv("GSUCO"))); CHECK(hipModuleGetFunction(&gfn, gmod, "frank_fp8_gemm"));
        const std::vector<uint8_t> fa = to_frag(ha, M, K), fb = to_frag(hb, N, K);
        uint8_t * ax; uint8_t * bx; float * pp;
        CHECK(hipMalloc(&ax, fa.size())); CHECK(hipMalloc(&bx, fb.size())); CHECK(hipMalloc(&pp, (size_t) gsu * M * N * 4));
        CHECK(hipMemcpy(ax, fa.data(), fa.size(), hipMemcpyHostToDevice)); CHECK(hipMemcpy(bx, fb.data(), fb.size(), hipMemcpyHostToDevice));
        CHECK(hipMemset(pp, 0x7f, (size_t) gsu * M * N * 4));
        struct { ext_args x; uint32_t gsu, pad; } x2{ {pp, pp, ax, bx, av1, sb1, (uint32_t) M, (uint32_t) N, (uint32_t) K, 0.f}, (uint32_t) gsu, 0 };
        size_t sz = 72;
        void * cfg[] = { HIP_LAUNCH_PARAM_BUFFER_POINTER, &x2, HIP_LAUNCH_PARAM_BUFFER_SIZE, &sz, HIP_LAUNCH_PARAM_END };
        CHECK(hipModuleLaunchKernel(gfn, (unsigned) (((M + 127) / 128) * ((N + 127) / 128) * gsu), 1, 1, 128, 1, 1, 0, 0, nullptr, cfg));
        CHECK(hipDeviceSynchronize());
        std::vector<float> all((size_t) gsu * M * N);
        CHECK(hipMemcpy(all.data(), pp, all.size() * 4, hipMemcpyDeviceToHost));
        for (int g = 0; g < gsu; ++g) for (size_t i = 0; i < acc.size(); ++i) acc[i] = acc[i] + all[(size_t) g * M * N + i];
        printf("# one launch of %s, %d workgroups\n", getenv("GSUCO"), ((M + 127) / 128) * ((N + 127) / 128) * gsu);
    } else
    for (int g = 0; g < gsu; ++g) {
        std::vector<int> blocks;
        for (int i = 0; i < q + (g < r ? 1 : 0); ++i) blocks.push_back(g + gsu * i);
        const int Ks = 64 * (int) blocks.size();
        const std::vector<uint8_t> fa = to_frag(pick_blocks(ha, M, K, blocks), M, Ks), fb = to_frag(pick_blocks(hb, N, K, blocks), N, Ks);
        uint8_t * ax; uint8_t * bx;
        CHECK(hipMalloc(&ax, fa.size())); CHECK(hipMalloc(&bx, fb.size()));
        CHECK(hipMemcpy(ax, fa.data(), fa.size(), hipMemcpyHostToDevice)); CHECK(hipMemcpy(bx, fb.data(), fb.size(), hipMemcpyHostToDevice));
        ext_args x{p, p, ax, bx, av1, sb1, (uint32_t) M, (uint32_t) N, (uint32_t) Ks, 0.f};
        size_t sz = sizeof(x);
        void * cfg[] = { HIP_LAUNCH_PARAM_BUFFER_POINTER, &x, HIP_LAUNCH_PARAM_BUFFER_SIZE, &sz, HIP_LAUNCH_PARAM_END };
        CHECK(hipModuleLaunchKernel(fn, (unsigned) (((M + 127) / 128) * ((N + 127) / 128)), 1, 1, 128, 1, 1, 0, 0, nullptr, cfg));
        CHECK(hipDeviceSynchronize());
        CHECK(hipMemcpy(part.data(), p, part.size() * 4, hipMemcpyDeviceToHost));
        for (size_t i = 0; i < acc.size(); ++i) acc[i] = acc[i] + part[i];
        CHECK(hipFree(ax)); CHECK(hipFree(bx));
    }
    std::vector<float> e0((size_t) M * N), e1((size_t) M * N);
    for (int n = 0; n < N; ++n) for (int m = 0; m < M; ++m) {
        volatile float t = acc[(size_t) n * M + m] * hsb;
        volatile float t2 = t * hav[m];
        e0[(size_t) n * M + m] = t2;
        volatile float t3 = t2 + 1.f * hc[(size_t) n * M + m];
        e1[(size_t) n * M + m] = t3;
    }
    int bad = 0;
    auto cmp = [&](const char * what, const std::vector<float> & e) {
        std::vector<float> r0((size_t) M * N);
        CHECK(hipMemcpy(r0.data(), d0, r0.size() * 4, hipMemcpyDeviceToHost));
        size_t nd = 0; double mx = 0, mr = 0;
        for (size_t i = 0; i < r0.size(); ++i) { nd += memcmp(&r0[i], &e[i], 4) != 0; mx = std::max(mx, (double) fabs(r0[i] - e[i])); mr = std::max(mr, (double) fabs(r0[i])); }
        printf("M %d N %d K %d GSU %d (%s): differing %zu of %zu, max |diff| %.3g (max |ref| %.3g) -> %s\n", M, N, K, gsu, what, nd, r0.size(), mx, mr,
               nd ? "DIFFERENT" : "bit-identical");
        bad += nd != 0;
    };
    float beta = 0.f;
    CHECKB(hipblasLtMatmul(h, desc, av, a, la, b, lb, &beta, d0, lc, d0, lc, &res[bi].algo, ws, res[bi].workspaceSize, 0));
    CHECK(hipDeviceSynchronize()); cmp("beta 0", e0);
    beta = 1.f;
    CHECKB(hipblasLtMatmul(h, desc, av, a, la, b, lb, &beta, c, lc, d0, lc, &res[bi].algo, ws, res[bi].workspaceSize, 0));
    CHECK(hipDeviceSynchronize()); cmp("beta 1", e1);
    return bad ? 1 : 0;
}
