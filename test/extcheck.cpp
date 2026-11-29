// extcheck: a GEMM kernel of this repo (code object, our 64-byte argument layout, docs/ABI.md) against hipBLASLt on the same
// operands, bit for bit.  The GEMM: D[N][M] f32 = alpha_vec[m] * scale_b *
// sum_k A[m][k] B[n][k] (+ C, beta 1), A fp8 e4m3 [M][K] (weights), B fp8 e4m3 [N][K] (activations), device alpha vector and B
// scale, hipBLASLt TN with HIPBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_HOST.
// The hipBLASLt solution: the heuristic candidate with solution index $IDX, else the one whose solution name equals $SOL (default:
// logic solution 626's name), else the heuristic's first (production's gate / up solution: IDX=131358 on hipBLASLt 100401); TENSILE_DB=0x40 prints the kernel hipBLASLt launches.
// Cases: beta 0; beta 1 with a separate C; beta 1 with C = D (in place).  REFCO=<code object> compares against that kernel instead.
// build: hipcc -O2 -std=c++17 --offload-arch=gfx1201 extcheck.cpp -lhipblaslt -o extcheck
// usage: extcheck CO [M N K] [KERNEL] (default 17408 2048 5248 frank_fp8_gemm); env REPS=n times each path n times (information
// only: a microbenchmark, not the real prefill).                                   (written by Claude (AI), 2026-11-28)
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <chrono>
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

// hipBLASLt 100401's runtime name of logic solution 626 (index 131358; 11-29: the name TensileLite's logic file gives differs)
static const char * SOL626 = "Cijk_Alik_Bljk_F8SS_BH_Bias_SHB_HA_S_SAB_SCD_SAV_UserArgs_MT128x128x64_MI16x16x1_SN_LDSB0_AFC1_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM1_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA0_DTLB0_DTLM0_DTVA0_DTVB1_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS1_ELFLR0_EMLLn1_FDSI0_GRPM1_GRVWA16_GRVWB16_GSUn1_GSUAMB_GSUC0_GSUWGMRR0_GLS0_HPLR0_ISA1201_ICIW0_IU1_K1_LDSTI0_LBSPPA256_LBSPPB0_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA32_LPB0_LPMXSA0_LPMXSB0_LPM0_LRVW16_LWPMn1_MIAV1_MIWT4_4_MXLIBL_MXSFNS_MO40_MGRIPM1_NTn1_NTA0_NTB0_NTC0_NTD0_NTE0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVMXSA0_NVMXSB0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB2_ONLL0_PAP0_PGL0_PGR1_PLR1_PKA0_SGROB0_SIA3_SS1_SU32_SUM1_SUS256_SPO0_SRVW0_SSO0_SVW4_SK0_SKFTR0_SKFDPO0_SKWS0_SKXCCM0_SNLL0_SIP1_SGRO0_TDMI0_TDMIM0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THMXSA0_THMXSB0_THM0_THWS0_TLDS1_TLDSM1_ULSGRO0_USL1_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGROn1_USI0_VSn1_VWA4_VWB4_WSGRA0_WSGRB0_WS32_WG32_4_1_WGM8_WGMXCC1_WGMXCCGn1";

// FRAG=1: the kernel under test reads A and B in the fragment layout (docs/ABI.md): rows padded to 64, per 64-row group and 64-byte
// K block 4 KB, the 8 loads (half h, row j) 512 bytes each, lane l's 16 bytes at (4h + j) * 512 + 16 l = row 4 (l % 16) + j,
// K bytes 32 h + 16 (l / 16) .. +15 of the block; the reference reads the usual row-major copies.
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

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: extcheck CO [M N K] [KERNEL]\n"); return 2; }
    const char * co = argv[1];
    const int M = argc > 4 ? atoi(argv[2]) : 17408, N = argc > 4 ? atoi(argv[3]) : 2048, K = argc > 4 ? atoi(argv[4]) : 5248;
    const char * kname = argc > 5 ? argv[5] : "frank_fp8_gemm";
    const char * sol = getenv("SOL") ? getenv("SOL") : SOL626;
    const int reps = getenv("REPS") ? atoi(getenv("REPS")) : 0;

    std::mt19937 rng(1234);
    std::vector<uint8_t> ha((size_t) M * K), hb((size_t) N * K);
    for (auto & v : ha) v = rand_e4m3(rng);
    for (auto & v : hb) v = rand_e4m3(rng);
    std::vector<float> hav(M), hc((size_t) M * N);
    std::uniform_real_distribution<float> u(0.01f, 1.f), uc(-100.f, 100.f);
    for (auto & v : hav) v = u(rng);
    for (auto & v : hc) v = uc(rng);
    const float hsb = 0.37f;

    uint8_t * a; uint8_t * b; float * av; float * sb; float * c; float * d0; float * d1;
    CHECK(hipMalloc(&a, ha.size())); CHECK(hipMalloc(&b, hb.size())); CHECK(hipMalloc(&av, M * 4)); CHECK(hipMalloc(&sb, 4));
    CHECK(hipMalloc(&c, hc.size() * 4)); CHECK(hipMalloc(&d0, hc.size() * 4)); CHECK(hipMalloc(&d1, hc.size() * 4));
    CHECK(hipMemcpy(a, ha.data(), ha.size(), hipMemcpyHostToDevice)); CHECK(hipMemcpy(b, hb.data(), hb.size(), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(av, hav.data(), M * 4, hipMemcpyHostToDevice)); CHECK(hipMemcpy(sb, &hsb, 4, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(c, hc.data(), hc.size() * 4, hipMemcpyHostToDevice));
    uint8_t * ax = a; uint8_t * bx = b;   // the operands the kernel under test reads
    if (getenv("FRAG")) {
        if (K % 64 != 0) { fprintf(stderr, "FRAG needs K %% 64 == 0\n"); return 2; }
        const std::vector<uint8_t> fa = to_frag(ha, M, K), fb = to_frag(hb, N, K);
        CHECK(hipMalloc(&ax, fa.size())); CHECK(hipMalloc(&bx, fb.size()));
        CHECK(hipMemcpy(ax, fa.data(), fa.size(), hipMemcpyHostToDevice)); CHECK(hipMemcpy(bx, fb.data(), fb.size(), hipMemcpyHostToDevice));
        printf("# kernel under test: A and B in the fragment layout (%zu + %zu bytes)\n", fa.size(), fb.size());
    }

    // hipBLASLt as lf_blt_gemm_q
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
    hipblasLtMatmulHeuristicResult_t res[32]; int nres = 0;
    CHECKB(hipblasLtMatmulAlgoGetHeuristic(h, desc, la, lb, lc, lc, pref, 32, res, &nres));
    if (getenv("LIST")) {
        for (int i = 0; i < nres; ++i) printf("# candidate %2d index %6d workspace %9zu %s%s\n", i, hipblaslt_ext::getIndexFromAlgo(res[i].algo),
                                           res[i].workspaceSize, hipblaslt_ext::getSolutionNameFromAlgo(h, res[i].algo) == sol ? "(the requested name) " : "",
                                           hipblaslt_ext::getSolutionNameFromAlgo(h, res[i].algo).c_str());
        if (getenv("LIST_ONLY")) return 0;
    }
    int bi = 0; bool found = false;
    const int want_idx = getenv("IDX") ? atoi(getenv("IDX")) : -1;   // a solution index instead of the name
    for (int i = 0; i < nres; ++i) {
        if (want_idx >= 0 ? hipblaslt_ext::getIndexFromAlgo(res[i].algo) == want_idx
                          : hipblaslt_ext::getSolutionNameFromAlgo(h, res[i].algo) == sol) { bi = i; found = true; break; }
    }
    printf("# M %d N %d K %d; hipBLASLt: %d candidates, %s (candidate %d, index %d)\n", M, N, K, nres,
           found ? "the requested solution" : "requested solution NOT offered, the first candidate", bi, hipblaslt_ext::getIndexFromAlgo(res[bi].algo));

    hipModule_t mod; hipFunction_t fn;
    CHECK(hipModuleLoad(&mod, co));
    CHECK(hipModuleGetFunction(&fn, mod, kname));
    const unsigned gx = (unsigned) (((M + 127) / 128) * ((N + 127) / 128));

    // REFCO=<code object>: the reference is that kernel (same layout, e.g. kernels/ref626) instead of hipBLASLt
    hipFunction_t rfn = nullptr; hipModule_t rmod;
    if (getenv("REFCO")) { CHECK(hipModuleLoad(&rmod, getenv("REFCO"))); CHECK(hipModuleGetFunction(&rfn, rmod, getenv("REFKERNEL") ? getenv("REFKERNEL") : kname)); }
    auto run_blt = [&](float * d, const float * cc, float beta) {
        if (rfn) {
            ext_args x{d, cc ? cc : d, a, b, av, sb, (uint32_t) M, (uint32_t) N, (uint32_t) K, beta};
            size_t sz = sizeof(x);
            void * cfg[] = { HIP_LAUNCH_PARAM_BUFFER_POINTER, &x, HIP_LAUNCH_PARAM_BUFFER_SIZE, &sz, HIP_LAUNCH_PARAM_END };
            CHECK(hipModuleLaunchKernel(rfn, (unsigned) (((M + 127) / 128) * ((N + 127) / 128)), 1, 1, 128, 1, 1, 0, 0, nullptr, cfg));
            return;
        }
        CHECKB(hipblasLtMatmul(h, desc, av, a, la, b, lb, &beta, cc ? cc : d, lc, d, lc, &res[bi].algo, ws, res[bi].workspaceSize, 0));
    };
    // CHUNK=<rows> (a multiple of 128): the kernel under test in blocks of that many rows of A, each writing its columns of D
    // through the row stride argument (72-byte arguments: a kernel made with tools/mkvar.py --ldd)
    const int chunk = getenv("CHUNK") ? atoi(getenv("CHUNK")) : 0;
    if (chunk) printf("# kernel under test in row blocks of %d (row stride argument)\n", chunk);
    auto run_ext = [&](float * d, const float * cc, float beta) {
        if (chunk > 0) {
            for (int m0 = 0; m0 < M; m0 += chunk) {
                const int mc = std::min(chunk, M - m0);
                struct { ext_args x; uint32_t ldd, pad; } x2{ {d + m0, (cc ? cc : d) + m0, ax + (size_t) m0 * K, bx, av + m0, sb,
                                                            (uint32_t) mc, (uint32_t) N, (uint32_t) K, beta}, (uint32_t) M, 0 };
                size_t sz = sizeof(x2);
                void * cfg[] = { HIP_LAUNCH_PARAM_BUFFER_POINTER, &x2, HIP_LAUNCH_PARAM_BUFFER_SIZE, &sz, HIP_LAUNCH_PARAM_END };
                CHECK(hipModuleLaunchKernel(fn, (unsigned) (((mc + 127) / 128) * ((N + 127) / 128)), 1, 1, 128, 1, 1, 0, 0, nullptr, cfg));
            }
            return;
        }
        ext_args x{d, cc ? cc : d, ax, bx, av, sb, (uint32_t) M, (uint32_t) N, (uint32_t) K, beta};
        size_t sz = sizeof(x);
        void * cfg[] = { HIP_LAUNCH_PARAM_BUFFER_POINTER, &x, HIP_LAUNCH_PARAM_BUFFER_SIZE, &sz, HIP_LAUNCH_PARAM_END };
        CHECK(hipModuleLaunchKernel(fn, gx, 1, 1, 128, 1, 1, 0, 0, nullptr, cfg));
    };
    // SUSTAIN=<seconds>: only the external kernel back to back for that long, TFLOPS every second (for gpu_metrics probes; with
    // NOCHECK=1 the hipBLASLt comparison is skipped, e.g. for the deliberately wrong ablation kernels of ablate.py)
    if (getenv("SUSTAIN")) {
        const double secs = atof(getenv("SUSTAIN"));
        const double flop = 2.0 * M * N * (double) K;
        auto t0 = std::chrono::steady_clock::now(), tl = t0; long n = 0;
        for (;;) {
            run_ext(d1, nullptr, 0.f); ++n;
            if (n % 8 == 0) {
                CHECK(hipDeviceSynchronize());
                const auto t = std::chrono::steady_clock::now();
                const double dt = std::chrono::duration<double>(t - tl).count();
                if (dt >= 1.0) {
                    printf("t=%5.1f s  %7.1f TFLOPS  (%.1f us per GEMM)\n", std::chrono::duration<double>(t - t0).count(), n * flop / dt / 1e12, 1e6 * dt / n);
                    fflush(stdout); tl = t; n = 0;
                }
                if (std::chrono::duration<double>(t - t0).count() >= secs) break;
            }
        }
        if (getenv("NOCHECK")) return 0;
    }
    std::vector<float> r0(hc.size()), r1(hc.size());
    int bad_cases = 0;
    auto compare = [&](const char * what) {
        CHECK(hipDeviceSynchronize());
        CHECK(hipMemcpy(r0.data(), d0, r0.size() * 4, hipMemcpyDeviceToHost)); CHECK(hipMemcpy(r1.data(), d1, r1.size() * 4, hipMemcpyDeviceToHost));
        size_t ndiff = 0, nnf = 0; double mx = 0, mref = 0;
        for (size_t i = 0; i < r0.size(); ++i) {
            if (memcmp(&r0[i], &r1[i], 4) != 0) ++ndiff;
            if (!std::isfinite(r1[i])) ++nnf;
            mx = std::max(mx, (double) std::fabs(r0[i] - r1[i])); mref = std::max(mref, (double) std::fabs(r0[i]));
        }
        printf("%-28s differing floats %zu of %zu, max |diff| %.3g (max |ref| %.3g), non-finite %zu -> %s\n", what, ndiff, r0.size(),
               mx, mref, nnf, ndiff == 0 ? "bit-identical" : "DIFFERENT");
        bad_cases += ndiff != 0;
    };
    // beta 0
    CHECK(hipMemset(d0, 0xff, r0.size() * 4)); CHECK(hipMemset(d1, 0x7f, r1.size() * 4));
    run_blt(d0, nullptr, 0.f); run_ext(d1, nullptr, 0.f); compare("beta 0");
    // beta 1, separate C
    run_blt(d0, c, 1.f); run_ext(d1, c, 1.f); compare("beta 1, C separate");
    // beta 1, C = D in place
    CHECK(hipMemcpy(d0, c, r0.size() * 4, hipMemcpyDeviceToDevice)); CHECK(hipMemcpy(d1, c, r1.size() * 4, hipMemcpyDeviceToDevice));
    run_blt(d0, d0, 1.f); run_ext(d1, d1, 1.f); compare("beta 1, C = D (in place)");

    if (reps > 0) {
        hipEvent_t e0, e1; CHECK(hipEventCreate(&e0)); CHECK(hipEventCreate(&e1));
        for (int round = 0; round < 2; ++round) {
            for (int which = 0; which < 2; ++which) {
                for (int i = 0; i < 5; ++i) which ? run_ext(d1, nullptr, 0.f) : run_blt(d0, nullptr, 0.f);
                CHECK(hipEventRecord(e0, 0));
                for (int i = 0; i < reps; ++i) which ? run_ext(d1, nullptr, 0.f) : run_blt(d0, nullptr, 0.f);
                CHECK(hipEventRecord(e1, 0)); CHECK(hipEventSynchronize(e1));
                float ms; CHECK(hipEventElapsedTime(&ms, e0, e1));
                printf("# round %d %-9s %8.1f us per GEMM (microbenchmark, information only)\n", round, which ? "external" : "hipBLASLt",
                       1000.f * ms / reps);
            }
        }
    }
    printf("%s\n", bad_cases == 0 ? "PASS: bit-identical in all cases" : "FAIL");
    return bad_cases == 0 ? 0 : 1;
}
