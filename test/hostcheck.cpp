// hostcheck: the host API (host/frank_wmma.h) on the GPU, end to end, against the CPU reference (host/frank_ref.hpp) and the
// reference kernel frank626 (= hipBLASLt's solution 626, bit for bit), over shapes with row, token and K tails.  Per case:
//   quant    the weight's row scales, the activations' scale and kept channels, and every byte of both fragment-layout buffers
//            (padding included) against the CPU reference: bit for bit
//   gemm     frank_gemm in one pass against frank626 on row-major copies of the same fp8 bytes (beta 0, and + C in place): bit for
//            bit
//   split    frank_gemm split in n slices (hipBLASLt's own count, and 2 / 3 slices) against frank626 per slice (alpha 1, scale 1:
//            the raw sums) on row-major copies of the slice's K blocks + the post-split sum on the CPU: bit for bit
//   sum      the production call (frank_gemm_splits' count) against the exact dot product of the fp8 bytes: within the f32
//            accumulation bound; also printed: the error against the f64 GEMM of the inputs (the fp8 quantization; information)
//   args     invalid arguments are refused
// usage: hostcheck [BUILD_DIR] (default build); env CASES=<i,j,...> (default all), SEED.  Exit 0: PASS.
// build: hipcc -O2 -std=c++17 --offload-arch=gfx1201 -Ihost test/hostcheck.cpp host/frank_wmma.cpp -o build/hostcheck
// Written by Claude (AI), 2026-12-11.  MIT (LICENSE).
#include "frank_wmma.h"
#include "frank_ref.hpp"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s: %s (line %d)\n", #x, hipGetErrorString(e_), __LINE__); exit(1); } } while (0)

using namespace frank_ref;

struct ext_args { float * d; const float * c; const uint8_t * a; const uint8_t * b; const float * alpha_vec; const float * scale_b;
                  uint32_t m, n, k; float beta; };
static_assert(sizeof(ext_args) == 64, "our layout is 64 bytes");

struct test_case {
    int64_t M, T, K; int keep; bool pow2, wpow2; frank_type wt, xt; int pad_w, pad_x; const char * note;
};
// M = weight rows, T = tokens (the ABI's N), K = the inputs' row length; pow2: FRANK_POW2 for the activations (the llama.cpp
// path's default), wpow2: for the weight scales too
static const test_case CASES[] = {
    {   20,  512,  2048,  64, true,  false, FRANK_TYPE_F16,  FRANK_TYPE_F32,  0, 0, "GDN beta / alpha, 1 of 3 cards (-sm tensor)" },
    {   24,  683,  2048,  64, true,  false, FRANK_TYPE_F16,  FRANK_TYPE_F32,  0, 0, "GDN beta / alpha, the 3rd card, a third of 2048 tokens" },
    {   20, 2048,  2048,  64, true,  true,  FRANK_TYPE_BF16, FRANK_TYPE_BF16, 0, 0, "bf16 in" },
    {   64, 2048,  2048,  64, true,  false, FRANK_TYPE_F16,  FRANK_TYPE_F32,  0, 0, "GDN beta / alpha, one card" },
    {  260, 2048,  8192,  64, true,  false, FRANK_TYPE_F16,  FRANK_TYPE_F32,  0, 0, "hyper-connection down + inject (260 rows)" },
    {  324,  512, 10240,  64, true,  false, FRANK_TYPE_F16,  FRANK_TYPE_F32,  0, 0, "hyper-connection down + inject (324 rows)" },
    { 8192,  683,   256,   0, true,  false, FRANK_TYPE_F16,  FRANK_TYPE_F32,  0, 0, "hyper-connection up (K 256), a third of the tokens" },
    { 2048, 1000,   512,   0, true,  false, FRANK_TYPE_F16,  FRANK_TYPE_F32,  0, 0, "shared expert down (K 512)" },
    { 3840,  683,  2048,  64, true,  false, FRANK_TYPE_F16,  FRANK_TYPE_F32,  0, 0, "qkv + z, 1 of 3 cards" },
    {  512, 2048,  2048,  64, true,  false, FRANK_TYPE_F16,  FRANK_TYPE_F32,  0, 0, "K / V" },
    {   48, 2048,  5248,  64, true,  false, FRANK_TYPE_F16,  FRANK_TYPE_F32,  0, 0, "an existing split shape (27B beta / alpha)" },
    { 5120, 2048,  6144,  64, true,  false, FRANK_TYPE_F16,  FRANK_TYPE_F32,  0, 0, "an existing large shape (27B output projections)" },
    {    1,    1,    64,   0, false, false, FRANK_TYPE_F32,  FRANK_TYPE_F32,  0, 0, "one row, one token" },
    {    4,   33,    64,   0, false, false, FRANK_TYPE_F32,  FRANK_TYPE_F16,  0, 0, "4 rows, 33 tokens" },
    {   17,   33,   100,   0, false, false, FRANK_TYPE_F32,  FRANK_TYPE_F16,  0, 0, "K tail (100 -> 128)" },
    {   63,   65,  1000,   8, true,  true,  FRANK_TYPE_F32,  FRANK_TYPE_F32,  3, 5, "K tail with kept channels, row strides" },
    {   65,  129,  1024,  64, true,  false, FRANK_TYPE_E4M3, FRANK_TYPE_F32,  0, 0, "fp8 weights (copied)" },
    {  130,  300,   192,   3, false, false, FRANK_TYPE_BF16, FRANK_TYPE_F32,  0, 7, "3 kept channels" },
    {  100,  300,   640, 248, true,  true,  FRANK_TYPE_F16,  FRANK_TYPE_F32,  0, 0, "the most kept channels" },
    { 1001, 1000,  1024,   0, false, false, FRANK_TYPE_F32,  FRANK_TYPE_F32,  0, 0, "no kept channels at K 1024; M % 4 = 1 (unaligned stores)" },
};

static uint16_t f32_to_f16_bits(const float v) { const _Float16 h = (_Float16) v; uint16_t b; memcpy(&b, &h, 2); return b; }
static uint16_t f32_to_bf16_bits(const float v) {
    const uint32_t u = bits(v);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// one input matrix: R rows of K values (row stride ld), typed bytes for the GPU and the exact float values for the reference
struct matrix {
    int64_t R = 0, K = 0, ld = 0; frank_type t = FRANK_TYPE_F32;
    std::vector<uint8_t> bytes; std::vector<float> f;
    size_t esize() const { return t == FRANK_TYPE_F32 ? 4 : t == FRANK_TYPE_E4M3 ? 1 : 2; }
    void set(const int64_t r, const int64_t k, const float v) {
        const size_t i = (size_t) (r * ld + k);
        switch (t) {
            case FRANK_TYPE_F32:  memcpy(&bytes[i * 4], &v, 4); f[i] = v; break;
            case FRANK_TYPE_F16:  { const uint16_t b = f32_to_f16_bits(v);  memcpy(&bytes[i * 2], &b, 2); f[i] = f16_to_f32(b); } break;
            case FRANK_TYPE_BF16: { const uint16_t b = f32_to_bf16_bits(v); memcpy(&bytes[i * 2], &b, 2); f[i] = bf16_to_f32(b); } break;
            case FRANK_TYPE_E4M3: { const uint8_t b = f32_to_e4m3(v); bytes[i] = b; f[i] = e4m3_to_f32(b); } break;
        }
    }
    void init(const int64_t r, const int64_t k, const int64_t pad, const frank_type ty) {
        R = r; K = k; ld = k + pad; t = ty;
        bytes.assign((size_t) (R * ld) * esize(), 0x5a);   // the padding between rows holds junk
        f.assign((size_t) (R * ld), NAN);
    }
};

static void * to_dev(const void * h, const size_t n) { void * d; CHECK(hipMalloc(&d, std::max<size_t>(n, 16))); CHECK(hipMemcpy(d, h, n, hipMemcpyHostToDevice)); return d; }
template <typename T> static std::vector<T> from_dev(const void * d, const size_t n) {
    std::vector<T> h(n); CHECK(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost)); return h;
}

static int g_fail = 0, g_runs = 0;
static void report(const char * what, const int ci, const size_t ndiff, const size_t n, const char * extra = "") {
    ++g_runs;
    const bool ok = ndiff == 0;
    g_fail += !ok;
    printf("  %-34s %s (%zu of %zu differ)%s\n", what, ok ? "PASS" : "FAIL", ndiff, n, extra);
    if (!ok) printf("FAIL case %d: %s\n", ci, what);
}

// frank626 (row-major operands): D = alpha_vec * scale_b * A B^T + beta C
static void run626(hipFunction_t fn, float * d, const float * c, const uint8_t * a, const uint8_t * b, const float * av, const float * sb,
                   const int64_t M, const int64_t N, const int64_t K, const float beta) {
    ext_args x{d, c ? c : d, a, b, av, sb, (uint32_t) M, (uint32_t) N, (uint32_t) K, beta};
    size_t sz = sizeof(x);
    void * cfg[] = { HIP_LAUNCH_PARAM_BUFFER_POINTER, &x, HIP_LAUNCH_PARAM_BUFFER_SIZE, &sz, HIP_LAUNCH_PARAM_END };
    CHECK(hipModuleLaunchKernel(fn, (unsigned) (((M + 127) / 128) * ((N + 127) / 128)), 1, 1, 128, 1, 1, 0, 0, nullptr, cfg));
}

static size_t count_diff_f32(const std::vector<float> & a, const std::vector<float> & b) {
    size_t n = 0;
    for (size_t i = 0; i < a.size(); ++i) n += memcmp(&a[i], &b[i], 4) != 0;
    return n;
}

static std::vector<uint8_t> read_file(const std::string & p) {
    std::ifstream f(p, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

// invalid arguments are refused before anything runs
static void check_args(const frank_ctx * ctx) {
    std::vector<std::string> bad;
    uint8_t * p; float * fp; int32_t * ip;
    CHECK(hipMalloc(&p, 1 << 20)); CHECK(hipMalloc(&fp, 1 << 20)); CHECK(hipMalloc(&ip, 1024));
    auto expect = [&](const hipError_t e, const char * what) { if (e != hipErrorInvalidValue) bad.push_back(what); };
    expect(frank_gemm(ctx, p, p, fp, fp, nullptr, fp, 16, 16, 100, 1, nullptr, 0, 0), "Kg % 64");
    expect(frank_gemm(ctx, p, p, fp, fp, nullptr, fp, 16, 16, 128, 3, nullptr, 0, 0), "splits > Kg / 64");
    expect(frank_gemm(ctx, p, p, fp, fp, nullptr, fp, 16, 16, 256, 2, nullptr, 0, 0), "split without workspace");
    expect(frank_gemm(ctx, p, p, fp, fp, nullptr, fp, 0, 16, 256, 1, nullptr, 0, 0), "M 0");
    expect(frank_gemm(ctx, p, p, nullptr, fp, nullptr, fp, 16, 16, 256, 1, nullptr, 0, 0), "alpha null");
    expect(frank_act_quantize(fp, FRANK_TYPE_F32, 4, 16, 16, 17, 0, p, p, fp, ip, 0), "keep > K");
    expect(frank_act_quantize(fp, FRANK_TYPE_F32, 4, 300, 300, 249, 0, p, p, fp, ip, 0), "keep > FRANK_KEEP_MAX");
    expect(frank_act_quantize(fp, FRANK_TYPE_F32, 4, 300, 300, 8, 0, p, p, fp, nullptr, 0), "keep without idx");
    expect(frank_act_quantize(fp, FRANK_TYPE_E4M3, 4, 64, 64, 0, 0, p, p, fp, nullptr, 0), "e4m3 activations");
    expect(frank_act_quantize(fp, FRANK_TYPE_F32, 4, 64, 63, 0, 0, p, p, fp, nullptr, 0), "ldx < K");
    expect(frank_act_quantize(fp, FRANK_TYPE_F32, 4, 300000, 300000, 248, 0, p, p, fp, ip, 0), "K too large for the top-k");
    expect(frank_weight_scales(p, FRANK_TYPE_E4M3, 4, 64, 64, 0, fp, 0), "scales of e4m3");
    expect(frank_weight_quantize(fp, FRANK_TYPE_F32, 4, 64, 64, nullptr, 0, nullptr, p, 0), "scale null");
    expect(frank_weight_quantize(fp, FRANK_TYPE_F32, 4, 64, 64, fp, 8, nullptr, p, 0), "keep without idx (weights)");
    CHECK(hipFree(p)); CHECK(hipFree(fp)); CHECK(hipFree(ip));
    std::string s;
    for (const auto & b : bad) s += (s.empty() ? " not refused: " : ", ") + b;
    printf("args\n");
    report("invalid arguments refused", -1, bad.size(), 14, s.c_str());
}

static void run_case(const int ci, const test_case & tc, const frank_ctx * ctx, hipFunction_t fn626, std::mt19937 & rng) {
    const int64_t M = tc.M, T = tc.T, K = tc.K;
    const int keep = tc.keep;
    const int64_t Kg = frank_k_gemm(K, keep);
    printf("case %d: M %lld T %lld K %lld (Kg %lld) keep %d%s%s, weights %s, activations %s: %s\n", ci, (long long) M, (long long) T,
           (long long) K, (long long) Kg, keep, tc.pow2 ? " pow2" : "", tc.wpow2 ? " wpow2" : "", tc.wt == FRANK_TYPE_F32 ? "f32" : tc.wt == FRANK_TYPE_F16 ? "f16" :
           tc.wt == FRANK_TYPE_BF16 ? "bf16" : "e4m3", tc.xt == FRANK_TYPE_F32 ? "f32" : tc.xt == FRANK_TYPE_F16 ? "f16" : "bf16", tc.note);

    // ---- inputs: activations N(0, 1) with ~1 % outlier channels x 20..100, a few exact and negative zeros; weights N(0, 0.02)
    // with a few outliers, the first row zero (its scale is 1); e4m3 weights: random codes
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(0.f, 1.f);
    matrix X, W;
    X.init(T, K, tc.pad_x, tc.xt);
    W.init(M, K, tc.pad_w, tc.wt);
    std::vector<float> chan((size_t) K, 1.f);
    for (auto & c : chan) if (ud(rng) < 0.01f) c = 20.f + 80.f * ud(rng);
    for (int64_t t = 0; t < T; ++t) for (int64_t k = 0; k < K; ++k) {
        const float u = ud(rng);
        X.set(t, k, u < 0.005f ? 0.f : u < 0.01f ? -0.f : nd(rng) * chan[(size_t) k]);
    }
    for (int64_t m = 0; m < M; ++m) for (int64_t k = 0; k < K; ++k) {
        float v;
        if (tc.wt == FRANK_TYPE_E4M3) {
            uint8_t b; do { b = (uint8_t) (rng() & 0xff); } while ((b & 0x7f) == 0x7f);
            v = e4m3_to_f32(b);
        } else {
            v = (m == 0 && M > 3) ? 0.f : nd(rng) * 0.02f * (ud(rng) < 0.001f ? 10.f : 1.f);
        }
        W.set(m, k, v);
    }

    // ---- the GPU: scales, activations (scale, kept channels), weights
    const size_t xq_bytes = frank_frag_bytes(T, K, keep), w8_bytes = frank_frag_bytes(M, K, keep);
    void * dx = to_dev(X.bytes.data(), X.bytes.size());
    void * dw = to_dev(W.bytes.data(), W.bytes.size());
    float * dscale; float * dsx; int32_t * didx; uint8_t * dxq; uint8_t * dw8; void * dws;
    CHECK(hipMalloc(&dscale, M * 4)); CHECK(hipMalloc(&dsx, 4)); CHECK(hipMalloc(&didx, std::max(keep, 1) * 4));
    CHECK(hipMalloc(&dxq, xq_bytes)); CHECK(hipMalloc(&dw8, w8_bytes)); CHECK(hipMalloc(&dws, frank_act_workspace_bytes(K, keep)));
    CHECK(hipMemset(dxq, 0xa5, xq_bytes)); CHECK(hipMemset(dw8, 0xa5, w8_bytes));   // every byte must be written
    std::vector<float> e4m3_alpha;
    if (tc.wt == FRANK_TYPE_E4M3) {   // the caller's own scales
        for (int64_t m = 0; m < M; ++m) e4m3_alpha.push_back(0.001f + 0.01f * ud(rng));
        CHECK(hipMemcpy(dscale, e4m3_alpha.data(), M * 4, hipMemcpyHostToDevice));
    } else {
        CHECK(frank_weight_scales(dw, tc.wt, M, K, W.ld, tc.wpow2 ? FRANK_POW2 : 0u, dscale, 0));
    }
    CHECK(frank_act_quantize(dx, tc.xt, T, K, X.ld, keep, tc.pow2 ? FRANK_POW2 : 0u, dws, dxq, dsx, keep ? didx : nullptr, 0));
    CHECK(frank_weight_quantize(dw, tc.wt, M, K, W.ld, dscale, keep, keep ? didx : nullptr, dw8, 0));
    CHECK(hipDeviceSynchronize());
    const std::vector<float> g_scale = from_dev<float>(dscale, (size_t) M);
    const float g_sx = from_dev<float>(dsx, 1)[0];
    const std::vector<int32_t> g_idx = keep ? from_dev<int32_t>(didx, (size_t) keep) : std::vector<int32_t>();
    const std::vector<uint8_t> g_xq = from_dev<uint8_t>(dxq, xq_bytes), g_w8 = from_dev<uint8_t>(dw8, w8_bytes);

    // ---- the reference
    // the activations' kept channels and scale (the activation pow2 flag applies to the batch amax)
    const act_result ra = act_quantize(X.f.data(), T, K, X.ld, keep, tc.pow2);
    const std::vector<float> r_scale = tc.wt == FRANK_TYPE_E4M3 ? e4m3_alpha : weight_scales(W.f.data(), M, K, W.ld, tc.wpow2);
    std::vector<uint8_t> w8in;
    if (tc.wt == FRANK_TYPE_E4M3) w8in = W.bytes;
    const std::vector<uint8_t> r_w8 = weight_quantize(W.f.data(), tc.wt == FRANK_TYPE_E4M3 ? w8in.data() : nullptr, M, K, W.ld,
                                                      r_scale.data(), keep, ra.idx.data());
    {
        size_t d = 0;
        for (int64_t m = 0; m < M; ++m) d += bits(g_scale[(size_t) m]) != bits(r_scale[(size_t) m]);
        report("quant: weight row scales", ci, d, (size_t) M);
        report("quant: activation scale", ci, bits(g_sx) != bits(ra.sx), 1);
        size_t di = 0;
        for (int j = 0; j < keep; ++j) di += g_idx[(size_t) j] != ra.idx[(size_t) j];
        report("quant: kept channels", ci, di, (size_t) keep);
        const std::vector<uint8_t> fx = to_frag(ra.x8, T, Kg), fw = to_frag(r_w8, M, Kg);
        auto bytes_diff = [&](const std::vector<uint8_t> & g, const std::vector<uint8_t> & r, const int64_t R, const char * what,
                              const std::vector<float> & src, const int64_t ld) {
            size_t n = 0, shown = 0;
            std::string ex;
            for (size_t i = 0; i < g.size(); ++i) if (g[i] != r[i]) {
                ++n;
                if (shown < 3) {   // where (row, column) and the input value
                    for (int64_t rr = 0; rr < round_up(R, 64) && shown < 3; ++rr) for (int64_t c = 0; c < Kg; ++c) {
                        if (frag_offset(rr, c, Kg) != i) continue;
                        char b[160];
                        snprintf(b, sizeof(b), " [row %lld col %lld: gpu %02x ref %02x, input %.9g]", (long long) rr, (long long) c, g[i], r[i],
                                 rr < R && c < K ? src[(size_t) (rr * ld + c)] : 0.f);
                        ex += b; ++shown; rr = round_up(R, 64);
                        break;
                    }
                }
            }
            report(what, ci, n, g.size(), ex.c_str());
        };
        bytes_diff(g_xq, fx, T, "quant: activation bytes (all)", X.f, X.ld);
        bytes_diff(g_w8, fw, M, "quant: weight bytes (all)", W.f, W.ld);
    }

    // ---- the GEMM on the GPU's bytes
    const std::vector<uint8_t> xr = from_frag(g_xq, T, Kg), wr = from_frag(g_w8, M, Kg);   // row-major copies for frank626
    uint8_t * dxr = (uint8_t *) to_dev(xr.data(), xr.size());
    uint8_t * dwr = (uint8_t *) to_dev(wr.data(), wr.size());
    const size_t ny = (size_t) (M * T);
    std::vector<float> hc(ny);
    std::uniform_real_distribution<float> uc(-2.f, 2.f);
    for (auto & v : hc) v = uc(rng);
    float * dc = (float *) to_dev(hc.data(), ny * 4);
    float * dy; float * dr; CHECK(hipMalloc(&dy, ny * 4)); CHECK(hipMalloc(&dr, ny * 4));
    std::vector<float> ones((size_t) M + 1, 1.f);
    float * d1 = (float *) to_dev(ones.data(), ones.size() * 4);   // alpha 1 and scale 1 for frank626's raw sums

    // one pass
    CHECK(hipMemset(dy, 0x7f, ny * 4)); CHECK(hipMemset(dr, 0xff, ny * 4));
    CHECK(frank_gemm(ctx, dw8, dxq, dscale, dsx, nullptr, dy, M, T, Kg, 1, nullptr, 0, 0));
    run626(fn626, dr, nullptr, dwr, dxr, dscale, dsx, M, T, Kg, 0.f);
    CHECK(hipDeviceSynchronize());
    report("gemm: one pass = frank626", ci, count_diff_f32(from_dev<float>(dy, ny), from_dev<float>(dr, ny)), ny);
    CHECK(hipMemcpy(dy, dc, ny * 4, hipMemcpyDeviceToDevice)); CHECK(hipMemcpy(dr, dc, ny * 4, hipMemcpyDeviceToDevice));
    CHECK(frank_gemm(ctx, dw8, dxq, dscale, dsx, dy, dy, M, T, Kg, 1, nullptr, 0, 0));
    run626(fn626, dr, dr, dwr, dxr, dscale, dsx, M, T, Kg, 1.f);
    CHECK(hipDeviceSynchronize());
    report("gemm: one pass + C in place = frank626", ci, count_diff_f32(from_dev<float>(dy, ny), from_dev<float>(dr, ny)), ny);

    // split: hipBLASLt's count and 2 / 3 slices
    const int nauto = frank_gemm_splits(ctx, M, T, Kg);
    std::set<int> ns;
    if (nauto > 1) ns.insert(nauto);
    if (frank_ctx_has_split(ctx)) for (int n : { 2, 3 }) if (n <= Kg / 64) ns.insert(n);
    std::vector<float> y_prod;   // the production call's result (frank_gemm_splits' count)
    for (const int n : ns) {
        const size_t wsb = frank_gemm_workspace_bytes(M, T, n);
        void * dgw; CHECK(hipMalloc(&dgw, wsb));
        // the reference: frank626 per slice on row-major copies of its K blocks, then the post-split sum on the CPU
        std::vector<float> parts((size_t) n * ny);
        for (int g = 0; g < n; ++g) {
            const std::vector<int64_t> blk = split_blocks(Kg, n, g);
            const int64_t Ks = 64 * (int64_t) blk.size();
            std::vector<uint8_t> ws((size_t) (M * Ks)), xs((size_t) (T * Ks));
            for (int64_t m = 0; m < M; ++m) for (size_t i = 0; i < blk.size(); ++i) memcpy(&ws[(size_t) (m * Ks + 64 * (int64_t) i)], &wr[(size_t) (m * Kg + 64 * blk[i])], 64);
            for (int64_t t = 0; t < T; ++t) for (size_t i = 0; i < blk.size(); ++i) memcpy(&xs[(size_t) (t * Ks + 64 * (int64_t) i)], &xr[(size_t) (t * Kg + 64 * blk[i])], 64);
            uint8_t * dws_ = (uint8_t *) to_dev(ws.data(), ws.size());
            uint8_t * dxs_ = (uint8_t *) to_dev(xs.data(), xs.size());
            run626(fn626, dr, nullptr, dws_, dxs_, d1, d1 + M, M, T, Ks, 0.f);
            CHECK(hipDeviceSynchronize());
            CHECK(hipMemcpy(&parts[(size_t) g * ny], dr, ny * 4, hipMemcpyDeviceToHost));
            CHECK(hipFree(dws_)); CHECK(hipFree(dxs_));
        }
        std::vector<float> ref0(ny), ref1(ny);
        split_sum(parts.data(), n, M, T, g_scale.data(), g_sx, nullptr, ref0.data());
        split_sum(parts.data(), n, M, T, g_scale.data(), g_sx, hc.data(), ref1.data());
        char what[96];
        CHECK(hipMemset(dy, 0x7f, ny * 4));
        CHECK(frank_gemm(ctx, dw8, dxq, dscale, dsx, nullptr, dy, M, T, Kg, n, dgw, wsb, 0));
        CHECK(hipDeviceSynchronize());
        const std::vector<float> y0 = from_dev<float>(dy, ny);
        snprintf(what, sizeof(what), "split: %d slices%s", n, n == nauto ? " (auto)" : "");
        report(what, ci, count_diff_f32(y0, ref0), ny);
        if (n == nauto) y_prod = y0;
        CHECK(hipMemcpy(dy, dc, ny * 4, hipMemcpyDeviceToDevice));
        CHECK(frank_gemm(ctx, dw8, dxq, dscale, dsx, dy, dy, M, T, Kg, n, dgw, wsb, 0));
        CHECK(hipDeviceSynchronize());
        snprintf(what, sizeof(what), "split: %d slices + C in place", n);
        report(what, ci, count_diff_f32(from_dev<float>(dy, ny), ref1), ny);
        CHECK(hipFree(dgw));
    }
    if (nauto == 1) {   // the production call is one pass
        CHECK(frank_gemm(ctx, dw8, dxq, dscale, dsx, nullptr, dy, M, T, Kg, 0, nullptr, 0, 0));
        CHECK(hipDeviceSynchronize());
        y_prod = from_dev<float>(dy, ny);
    }

    // ---- the production result against the exact dot products of the fp8 bytes, and against the f64 GEMM of the inputs
    {
        std::vector<std::pair<int64_t, int64_t>> s;   // (token, row) samples: all, or the corners and 4096 random ones
        if (ny <= 65536) {
            for (int64_t t = 0; t < T; ++t) for (int64_t m = 0; m < M; ++m) s.push_back({ t, m });
        } else {
            for (int64_t t : { (int64_t) 0, T - 1 }) for (int64_t m : { (int64_t) 0, M - 1 }) s.push_back({ t, m });
            for (int i = 0; i < 4096; ++i) s.push_back({ (int64_t) (rng() % (uint64_t) T), (int64_t) (rng() % (uint64_t) M) });
        }
        size_t bad = 0, nonfinite = 0;
        double worst = 0, e2 = 0, r2 = 0;
        for (const auto & tm : s) {
            const int64_t t = tm.first, m = tm.second;
            const dot_result d = dot(&wr[(size_t) (m * Kg)], &xr[(size_t) (t * Kg)], Kg);
            const float y = y_prod[(size_t) (t * M + m)];
            const float ref = finish((float) d.sum, g_sx, g_scale[(size_t) m], nullptr);
            const double scale = (double) g_sx * std::fabs((double) g_scale[(size_t) m]);
            const double tol = ((double) Kg / 16 + 32) * std::ldexp(1.0, -23) * d.mag * scale + 1e-30;
            if (!std::isfinite(y)) ++nonfinite;
            const double err = std::fabs((double) y - (double) ref);
            if (!(err <= tol)) ++bad;
            worst = std::max(worst, tol > 0 ? err / tol : 0.0);
            double exact = 0;   // the f64 GEMM of the (type-rounded) inputs
            for (int64_t k = 0; k < K; ++k) exact += (double) W.f[(size_t) (m * W.ld + k)] * (double) X.f[(size_t) (t * X.ld + k)];
            if (tc.wt == FRANK_TYPE_E4M3) exact *= (double) g_scale[(size_t) m];
            e2 += (y - exact) * (y - exact); r2 += exact * exact;
        }
        char ex[160];
        snprintf(ex, sizeof(ex), "; worst |err| / bound %.3f, non-finite %zu; fp8 error against the f64 GEMM of the inputs: rms %.3g of rms",
                 worst, nonfinite, r2 > 0 ? std::sqrt(e2 / r2) : 0.0);
        report("sum: production call vs exact dot", ci, bad + nonfinite, s.size(), ex);
    }
    for (void * p : { (void *) dx, dw, (void *) dscale, (void *) dsx, (void *) didx, (void *) dxq, (void *) dw8, dws, (void *) dxr,
                      (void *) dwr, (void *) dc, (void *) dy, (void *) dr, (void *) d1 }) CHECK(hipFree(p));
}

int main(int argc, char ** argv) {
    const std::string dir = argc > 1 ? argv[1] : "build";
    std::mt19937 rng(getenv("SEED") ? (unsigned) atoi(getenv("SEED")) : 20261211u);
    std::set<int> only;
    if (getenv("CASES")) { std::stringstream ss(getenv("CASES")); std::string t; while (std::getline(ss, t, ',')) only.insert(atoi(t.c_str())); }

    // the context from code-object images in memory (as an embedding caller does); the file loader is checked too
    const std::vector<uint8_t> gemm_co = read_file(dir + "/frank_v2.co"), split_co = read_file(dir + "/frank_v2_gsu.co");
    if (gemm_co.empty() || split_co.empty()) { fprintf(stderr, "no %s/frank_v2.co or frank_v2_gsu.co (tools/build.sh)\n", dir.c_str()); return 2; }
    frank_ctx * ctx = nullptr; frank_ctx * ctx_files = nullptr;
    CHECK(frank_ctx_create(&ctx, gemm_co.data(), split_co.data()));
    CHECK(frank_ctx_create_from_files(&ctx_files, (dir + "/frank_v2.co").c_str(), nullptr));
    printf("device %d: %d CUs; split-K kernel %s; file loader without it: split %d\n", frank_ctx_device(ctx), frank_ctx_cus(ctx),
           frank_ctx_has_split(ctx) ? "loaded" : "missing", frank_ctx_has_split(ctx_files));
    if (frank_gemm_splits(ctx_files, 20, 512, 2176) != 1) { printf("FAIL: splits without the split-K kernel\n"); ++g_fail; }
    hipModule_t m626; hipFunction_t fn626;
    CHECK(hipModuleLoad(&m626, (dir + "/frank626.co").c_str()));
    CHECK(hipModuleGetFunction(&fn626, m626, "frank_fp8_gemm"));

    check_args(ctx);
    const int nc = (int) (sizeof(CASES) / sizeof(CASES[0]));
    for (int i = 0; i < nc; ++i) {
        if (!only.empty() && !only.count(i)) continue;
        run_case(i, CASES[i], ctx, fn626, rng);
        fflush(stdout);
    }
    frank_ctx_destroy(ctx_files);
    frank_ctx_destroy(ctx);
    printf("RUNS %d FAILED %d\n%s\n", g_runs, g_fail, g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
