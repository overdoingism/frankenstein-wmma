// epicheck: the output-epilogue kernels (tools/mkepi.py; docs/ABI.md, "Output epilogue") bit for bit against references.
//   out[n][m] = round_T(fma(d, s_tok[n], bias[m])), T = bf16 / f16 / f32 (from the kernel's name)
//   fp8 kernels (frank_fp8_gemm_*): d = what frank_v2 writes with scale_b = 1 (REFCO, default build/frank_v2.co), then a separate
//     conversion kernel with the HIP code of the request (__float2bfloat16(__builtin_fmaf(d, s, b)), __float2half_rn(...)): the
//     result must be the same bits;
//   i8 kernels (frank_i8_gemm_*): d = alpha[m] * float(acc), acc the exact int32 sum (a plain GPU kernel), then the same conversion
//     kernels (f32: fmaf); plus a CPU check of SAMPLE random elements against the definition (exact int sum; bf16: fmaf then round
//     to nearest even; f16: the exact d * s + b rounded once to f16; f32: fmaf).
// A and B random (fp8 e4m3 / int8 -127..127), in the fragment layout (docs/ABI.md); alpha_vec, the token scales and the bias random
// with both signs, some bias values +-0.  NULLTOK=1: ScaleTok null (every token takes the scale at offset 60, here 0.75);
// NULLBIAS=1: bias null.  REPS=n: also times the kernel n times (and, for fp8, frank_v2 + the conversion kernel) -- a
// microbenchmark, information only.
// The fused kernels (added 2026-12-02), i8 only:
//   *_f32_addc: out = fma(d, s_tok[n], +0) + C[n][m], C at offset 8 (random f32; INPLACE=1: C is the output buffer itself);
//     reference: the f32 value as above, then an ADD kernel;
//   *_glu: rows 4q + j gate / 4q + 2 + j up (j = 0, 1), out[n][2q + j] = silu(y[n][4q + j]) * y[n][4q + 2 + j], y = fma(d, s_tok[n],
//     +0); reference: y as above, then a GLU kernel with ggml-cuda's op_silu (x / (1 + expf(-x))) -- only the GPU reference is bit
//     for bit (the CPU check of _glu allows 1e-5 relative: the CPU's expf is not the GPU's).
//   REPS also times the unfused pair: frank_i8_gemm_f32 (REFCO, default build/frank_v2_i8_f32.co) + the ADD / GLU kernel.
// build: hipcc -O2 -std=c++17 --offload-arch=gfx1201 epicheck.cpp -o epicheck
// usage: epicheck CO KERNEL [M N K]                                          (written by Claude (AI), 2026-12-02)
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s: %s (line %d)\n", #x, hipGetErrorString(e_), __LINE__); exit(1); } } while (0)

struct epi_args { void * out; const void * bias; const uint8_t * a; const uint8_t * b; const float * alpha_vec; const float * s_tok;
                  uint32_t m, n, k; float scale; };
static_assert(sizeof(epi_args) == 64, "64 bytes");
struct ext_args { float * d; const float * c; const uint8_t * a; const uint8_t * b; const float * alpha_vec; const float * scale_b;
                  uint32_t m, n, k; float beta; };
static_assert(sizeof(ext_args) == 64, "64 bytes");

// the conversion step of the request, as written there
extern "C" __global__ void conv_bf16(const float * __restrict__ D, const float * __restrict__ s, const __hip_bfloat16 * __restrict__ bias,
                                     __hip_bfloat16 * __restrict__ out, int M, int N, float s0) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) M * N) return;
    const int n = i / M, m = i % M;
    const float d = D[i], sc = s ? s[n] : s0, bb = bias ? __bfloat162float(bias[m]) : 0.f;
    out[i] = __float2bfloat16(__builtin_fmaf(d, sc, bb));
}
extern "C" __global__ void conv_f16(const float * __restrict__ D, const float * __restrict__ s, const __half * __restrict__ bias,
                                    __half * __restrict__ out, int M, int N, float s0) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) M * N) return;
    const int n = i / M, m = i % M;
    const float d = D[i], sc = s ? s[n] : s0, bb = bias ? __half2float(bias[m]) : 0.f;
    out[i] = __float2half_rn(__builtin_fmaf(d, sc, bb));
}
extern "C" __global__ void conv_f32(const float * __restrict__ D, const float * __restrict__ s, const float * __restrict__ bias,
                                    float * __restrict__ out, int M, int N, float s0) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) M * N) return;
    const int n = i / M, m = i % M;
    out[i] = __builtin_fmaf(D[i], s ? s[n] : s0, bias ? bias[m] : 0.f);
}
// --addc's reference: the f32 product plus C (one rounding, as ggml-cuda's ADD after the GEMM); --glu's: ggml-cuda's SwiGLU
extern "C" __global__ void add_ref(float * __restrict__ y, const float * __restrict__ c, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = y[i] + c[i];
}
__device__ __forceinline__ float op_silu(float x) { return x / (1.0f + expf(-x)); }
extern "C" __global__ void glu_ref(const float * __restrict__ y, float * __restrict__ out, int M, int N) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int F = M / 2;
    if (i >= (size_t) N * F) return;
    const int n = i / F, c = i % F, q = c / 2, j = c % 2;
    const float v = op_silu(y[(size_t) n * M + 4 * q + j]) * y[(size_t) n * M + 4 * q + 2 + j];
    out[i] = v;
}
// the i8 reference d = alpha[m] * float(sum_k A[m][k] B[n][k]) from row-major int8 (exact int32 sum, any order)
extern "C" __global__ void ref_i8(const int8_t * __restrict__ A, const int8_t * __restrict__ B, const float * __restrict__ alpha,
                                  float * __restrict__ D, int M, int N, int K) {
    __shared__ int8_t sa[16][64], sb[16][64];
    const int m = blockIdx.x * 16 + threadIdx.x, n = blockIdx.y * 16 + threadIdx.y;
    int acc = 0;
    for (int k0 = 0; k0 < K; k0 += 64) {
        for (int t = threadIdx.y * 16 + threadIdx.x; t < 16 * 64; t += 256) {
            const int r = t / 64, c = t % 64;
            sa[r][c] = (blockIdx.x * 16 + r < M) ? A[(size_t) (blockIdx.x * 16 + r) * K + k0 + c] : 0;
            sb[r][c] = (blockIdx.y * 16 + r < N) ? B[(size_t) (blockIdx.y * 16 + r) * K + k0 + c] : 0;
        }
        __syncthreads();
        for (int c = 0; c < 64; ++c) acc += (int) sa[threadIdx.x][c] * (int) sb[threadIdx.y][c];
        __syncthreads();
    }
    if (m < M && n < N) D[(size_t) n * M + m] = __fmul_rn(alpha[m], __int2float_rn(acc));
}

static std::vector<uint8_t> to_frag(const std::vector<uint8_t> & src, const int R, const int K) {   // as test/extcheck.cpp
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
static uint8_t f_to_e4m3(float x) {   // round to nearest even, saturating at 448
    const uint8_t sg = std::signbit(x) ? 0x80 : 0; float a = std::fabs(x);
    if (a >= 448.f) return sg | 0x7e;
    if (a < std::ldexp(1.f, -6)) { const int m = (int) std::nearbyint(a / std::ldexp(1.f, -9)); return sg | (uint8_t) m; }  // m == 8: 2^-6
    int e = std::ilogb(a); int m = (int) std::nearbyint(a / std::ldexp(1.f, e - 3));
    if (m == 16) { ++e; m = 8; }
    const int c = ((e + 7) << 3) | (m - 8);
    return sg | (uint8_t) std::min(c, 0x7e);
}
static uint32_t fbits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float bitsf(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }
static uint16_t bf16_rne(float x) {                   // the compiler's __float2bfloat16
    const uint32_t u = fbits(x);
    if (std::isnan(x)) return (uint16_t) ((u | 0x400000) >> 16);
    return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
static float bf16_to_f(uint16_t h) { return bitsf((uint32_t) h << 16); }
static float f16_to_f(uint16_t h) {
    const int s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
    float v = e == 0 ? std::ldexp((float) m, -24) : e == 31 ? (m ? NAN : INFINITY) : std::ldexp((float) (m + 1024), e - 25);
    return s ? -v : v;
}
#pragma clang fp contract(off)
// round the exact value hi + lo (|lo| <= ulp(hi) / 2, from TwoSum) to f16, nearest even
static uint16_t f16_round_exact(double hi, double lo) {
    const uint16_t sgn = std::signbit(hi) ? 0x8000 : 0;
    if (std::isnan(hi)) return sgn | 0x7e00;
    if (std::isinf(hi)) return sgn | 0x7c00;
    double a = std::fabs(hi), b = std::signbit(hi) ? -lo : lo;
    if (a == 0) return sgn;
    int e = std::ilogb(a); if (e < -14) e = -14;
    const double q = std::ldexp(1.0, e - 10), t = a / q, bq = b / q;
    double fl = std::floor(t); const double fr = t - fl;
    if (fr > 0.5 || (fr == 0.5 && (bq > 0 || (bq == 0 && std::fmod(fl, 2.0) == 1.0)))) fl += 1;
    const double r = fl * q;
    if (r > 65504.0) return sgn | 0x7c00;
    if (r < std::ldexp(1.0, -14)) return sgn | (uint16_t) (r / std::ldexp(1.0, -24));
    const int re = std::ilogb(r);
    return sgn | (uint16_t) (((re + 15) << 10) | (uint16_t) (r / std::ldexp(1.0, re - 10) - 1024));
}
static uint16_t f16_fma_once(float d, float s, float b) {   // round(d * s + b) to f16 once, from the exact value
    const double p = (double) d * (double) s, bd = b;          // exact product (24 + 24 bits)
    const double hi = p + bd, bb = hi - p, lo = (p - (hi - bb)) + (bd - bb);
    return f16_round_exact(hi, lo);
}
#pragma clang fp contract(on)

int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: epicheck CO KERNEL [M N K]\n"); return 2; }
    const std::string kname = argv[2];
    const bool i8 = kname.find("_i8_") != std::string::npos;
    auto ends = [&](const char * x) { const size_t n = strlen(x); return kname.size() >= n && kname.compare(kname.size() - n, n, x) == 0; };
    const bool addc = ends("_addc"), glu = ends("_glu");
    const std::string T = addc || glu ? "f32" : kname.substr(kname.rfind('_') + 1);
    const int elt = T == "f32" ? 4 : 2;
    if ((addc || glu) && !i8) { fprintf(stderr, "the fused kernels: i8 only\n"); return 2; }
    const bool inplace = addc && getenv("INPLACE") && atoi(getenv("INPLACE"));
    const int M = argc > 5 ? atoi(argv[3]) : 1024, N = argc > 5 ? atoi(argv[4]) : 1000, K = argc > 5 ? atoi(argv[5]) : 1024;
    const bool null_tok = getenv("NULLTOK") && atoi(getenv("NULLTOK")), null_bias = addc || glu || (getenv("NULLBIAS") && atoi(getenv("NULLBIAS")));
    const int MO = glu ? M / 2 : M;   // the output's row length
    const int reps = getenv("REPS") ? atoi(getenv("REPS")) : 0;
    const int sample = getenv("SAMPLE") ? atoi(getenv("SAMPLE")) : 20000;
    if (K % 64 || M % 4) { fprintf(stderr, "K %% 64 == 0 and M %% 4 == 0\n"); return 2; }
    const float s0 = 0.75f;

    std::mt19937 rng(4321 + M + 7 * N + 13 * K);
    std::vector<uint8_t> ha((size_t) M * K), hb((size_t) N * K);
    const bool gauss = getenv("DATA") && std::string(getenv("DATA")) == "gauss";   // quantized N(0, 1): |x| = 4 -> 127 / 448
    std::normal_distribution<float> gn(0.f, 1.f);
    auto gen = [&]() -> uint8_t {
        if (!gauss) return i8 ? (uint8_t) (int8_t) ((int) (rng() % 255) - 127) : rand_e4m3(rng);
        const float g = gn(rng);
        return i8 ? (uint8_t) (int8_t) std::max(-127, std::min(127, (int) std::nearbyint(g * 127.f / 4.f))) : f_to_e4m3(g * 112.f);
    };
    for (auto & v : ha) v = gen();
    for (auto & v : hb) v = gen();
    std::uniform_real_distribution<float> ua(0.01f, 1.f), us(0.001f, 0.1f), ub(-4.f, 4.f);
    std::vector<float> hal(M), hs(N), hbias_f(M);
    for (auto & v : hal) v = ua(rng) * ((rng() & 7) == 0 ? -1.f : 1.f);
    for (auto & v : hs) v = us(rng) * ((rng() & 7) == 0 ? -1.f : 1.f);
    for (auto & v : hbias_f) v = (rng() % 16 == 0) ? ((rng() & 1) ? -0.f : 0.f) : ub(rng);
    if (getenv("NANTEST") && atoi(getenv("NANTEST"))) {   // NaN / inf in alpha_vec, the token scales and the bias (rounding's NaN path)
        for (int m = 3; m < M; m += 17) hal[m] = bitsf(m % 2 ? 0x7fa00001u : 0xffffffffu);
        for (int n = 5; n < N; n += 13) hs[n] = n % 2 ? INFINITY : -INFINITY;
        for (int m = 11; m < M; m += 29) hbias_f[m] = bitsf(m % 2 ? 0x7fc12345u : 0xff812345u);
    }
    std::vector<uint16_t> hbias16(M);   // the bias in the output's type (bf16 / f16) and its exact f32 value
    for (int m = 0; m < M; ++m) {
        if (T == "bf16") { hbias16[m] = bf16_rne(hbias_f[m]); hbias_f[m] = bf16_to_f(hbias16[m]); }
        if (T == "f16") { hbias16[m] = hbias_f[m] == 0 ? (std::signbit(hbias_f[m]) ? 0x8000 : 0) : f16_fma_once(hbias_f[m], 1.f, 0.f); hbias_f[m] = f16_to_f(hbias16[m]); }
    }
    std::vector<float> hc(addc ? (size_t) N * M : 0);   // --addc's C: random, both signs, some +-0
    { std::uniform_real_distribution<float> uc(-8.f, 8.f); for (auto & v : hc) v = (rng() % 32 == 0) ? ((rng() & 1) ? -0.f : 0.f) : uc(rng); }
    const std::vector<uint8_t> fa = to_frag(ha, M, K), fb = to_frag(hb, N, K);
    uint8_t *a, *b, *ar, *br; float *al, *sv, *bf32, *dref, *cdev = nullptr, *ytmp = nullptr; void *b16, *out, *outr;
    CHECK(hipMalloc(&a, fa.size())); CHECK(hipMalloc(&b, fb.size()));
    CHECK(hipMalloc(&al, M * 4)); CHECK(hipMalloc(&sv, N * 4)); CHECK(hipMalloc(&bf32, M * 4)); CHECK(hipMalloc(&b16, M * 2));
    CHECK(hipMalloc(&dref, (size_t) N * M * 4)); CHECK(hipMalloc(&out, (size_t) N * M * elt)); CHECK(hipMalloc(&outr, (size_t) N * M * elt));
    if (addc) { CHECK(hipMalloc(&cdev, (size_t) N * M * 4)); CHECK(hipMemcpy(cdev, hc.data(), (size_t) N * M * 4, hipMemcpyHostToDevice)); }
    if (glu) CHECK(hipMalloc(&ytmp, (size_t) N * M * 4));
    CHECK(hipMemcpy(a, fa.data(), fa.size(), hipMemcpyHostToDevice)); CHECK(hipMemcpy(b, fb.data(), fb.size(), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(al, hal.data(), M * 4, hipMemcpyHostToDevice)); CHECK(hipMemcpy(sv, hs.data(), N * 4, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(bf32, hbias_f.data(), M * 4, hipMemcpyHostToDevice)); CHECK(hipMemcpy(b16, hbias16.data(), M * 2, hipMemcpyHostToDevice));
    CHECK(hipMemset(out, 0x5a, (size_t) N * M * elt)); CHECK(hipMemset(outr, 0xa5, (size_t) N * M * elt));
    const void * bias_dev = addc ? (inplace ? out : (const void *) cdev) : null_bias ? nullptr : (T == "f32" ? (const void *) bf32 : (const void *) b16);
    const float * tok_dev = null_tok ? nullptr : sv;

    hipModule_t mod; hipFunction_t fn;
    CHECK(hipModuleLoad(&mod, argv[1])); CHECK(hipModuleGetFunction(&fn, mod, kname.c_str()));
    const unsigned grid = (unsigned) (((M + 127) / 128) * ((N + 127) / 128));
    auto run = [&]() {
        if (inplace) CHECK(hipMemcpyAsync(out, cdev, (size_t) N * M * 4, hipMemcpyDeviceToDevice, 0));   // C, overwritten in place
        epi_args x{out, bias_dev, a, b, al, tok_dev, (uint32_t) M, (uint32_t) N, (uint32_t) K, s0};
        size_t sz = sizeof(x);
        void * cfg[] = { HIP_LAUNCH_PARAM_BUFFER_POINTER, &x, HIP_LAUNCH_PARAM_BUFFER_SIZE, &sz, HIP_LAUNCH_PARAM_END };
        CHECK(hipModuleLaunchKernel(fn, grid, 1, 1, 128, 1, 1, 0, 0, nullptr, cfg));
    };
    // the reference d (f32 [N][M])
    hipFunction_t rfn = nullptr; float * one = nullptr;
    auto run_ref_d = [&]() {
        if (!i8) {
            ext_args x{dref, dref, a, b, al, one, (uint32_t) M, (uint32_t) N, (uint32_t) K, 0.f};
            size_t sz = sizeof(x);
            void * cfg[] = { HIP_LAUNCH_PARAM_BUFFER_POINTER, &x, HIP_LAUNCH_PARAM_BUFFER_SIZE, &sz, HIP_LAUNCH_PARAM_END };
            CHECK(hipModuleLaunchKernel(rfn, grid, 1, 1, 128, 1, 1, 0, 0, nullptr, cfg));
        } else {
            hipLaunchKernelGGL(ref_i8, dim3((M + 15) / 16, (N + 15) / 16), dim3(16, 16), 0, 0, (const int8_t *) ar, (const int8_t *) br, al, dref, M, N, K);
        }
    };
    auto run_conv = [&]() {
        const size_t tot = (size_t) N * M; const unsigned g = (unsigned) ((tot + 255) / 256);
        if (T == "bf16") hipLaunchKernelGGL(conv_bf16, dim3(g), dim3(256), 0, 0, dref, tok_dev, (const __hip_bfloat16 *) bias_dev, (__hip_bfloat16 *) outr, M, N, s0);
        if (T == "f16") hipLaunchKernelGGL(conv_f16, dim3(g), dim3(256), 0, 0, dref, tok_dev, (const __half *) bias_dev, (__half *) outr, M, N, s0);
        if (T == "f32" && !addc && !glu) hipLaunchKernelGGL(conv_f32, dim3(g), dim3(256), 0, 0, dref, tok_dev, (const float *) bias_dev, (float *) outr, M, N, s0);
        if (addc) {
            hipLaunchKernelGGL(conv_f32, dim3(g), dim3(256), 0, 0, dref, tok_dev, (const float *) nullptr, (float *) outr, M, N, s0);
            hipLaunchKernelGGL(add_ref, dim3(g), dim3(256), 0, 0, (float *) outr, (const float *) cdev, tot);
        }
        if (glu) {
            hipLaunchKernelGGL(conv_f32, dim3(g), dim3(256), 0, 0, dref, tok_dev, (const float *) nullptr, ytmp, M, N, s0);
            hipLaunchKernelGGL(glu_ref, dim3((unsigned) ((tot / 2 + 255) / 256)), dim3(256), 0, 0, (const float *) ytmp, (float *) outr, M, N);
        }
    };
    // REPS, the fused kernels: the unfused pair -- frank_i8_gemm_f32 (REFCO) into ytmp / outr, then the ADD / GLU kernel
    hipFunction_t ufn = nullptr;
    if ((addc || glu) && (getenv("REPS") && atoi(getenv("REPS")) > 0)) {
        hipModule_t umod; const char * uco = getenv("REFCO") ? getenv("REFCO") : "build/frank_v2_i8_f32.co";
        CHECK(hipModuleLoad(&umod, uco)); CHECK(hipModuleGetFunction(&ufn, umod, "frank_i8_gemm_f32"));
        if (!ytmp) CHECK(hipMalloc(&ytmp, (size_t) N * M * 4));
    }
    auto run_unfused_gemm = [&]() {
        epi_args x{ytmp, nullptr, a, b, al, tok_dev, (uint32_t) M, (uint32_t) N, (uint32_t) K, s0};
        size_t sz = sizeof(x);
        void * cfg[] = { HIP_LAUNCH_PARAM_BUFFER_POINTER, &x, HIP_LAUNCH_PARAM_BUFFER_SIZE, &sz, HIP_LAUNCH_PARAM_END };
        CHECK(hipModuleLaunchKernel(ufn, grid, 1, 1, 128, 1, 1, 0, 0, nullptr, cfg));
    };
    auto run_unfused_op = [&]() {
        const size_t tot = (size_t) N * M; const unsigned g = (unsigned) ((tot + 255) / 256);
        if (addc) hipLaunchKernelGGL(add_ref, dim3(g), dim3(256), 0, 0, ytmp, (const float *) cdev, tot);
        else hipLaunchKernelGGL(glu_ref, dim3((unsigned) ((tot / 2 + 255) / 256)), dim3(256), 0, 0, (const float *) ytmp, (float *) outr, M, N);
    };
    if (!i8) {
        hipModule_t rmod; const char * rco = getenv("REFCO") ? getenv("REFCO") : "build/frank_v2.co";
        CHECK(hipModuleLoad(&rmod, rco)); CHECK(hipModuleGetFunction(&rfn, rmod, "frank_fp8_gemm"));
        const float h1 = 1.f; CHECK(hipMalloc(&one, 4)); CHECK(hipMemcpy(one, &h1, 4, hipMemcpyHostToDevice));
    } else {
        CHECK(hipMalloc(&ar, ha.size())); CHECK(hipMalloc(&br, hb.size()));
        CHECK(hipMemcpy(ar, ha.data(), ha.size(), hipMemcpyHostToDevice)); CHECK(hipMemcpy(br, hb.data(), hb.size(), hipMemcpyHostToDevice));
    }
    const bool nocheck = getenv("NOCHECK") && atoi(getenv("NOCHECK"));
    int rc = 0;
    if (!nocheck) {
    run(); run_ref_d(); run_conv(); CHECK(hipDeviceSynchronize());
    std::vector<uint8_t> ho((size_t) N * MO * elt), hr((size_t) N * MO * elt);
    CHECK(hipMemcpy(ho.data(), out, ho.size(), hipMemcpyDeviceToHost)); CHECK(hipMemcpy(hr.data(), outr, hr.size(), hipMemcpyDeviceToHost));
    size_t bad = 0;
    for (size_t i = 0; i < (size_t) N * MO; ++i) {
        if (memcmp(&ho[i * elt], &hr[i * elt], elt)) {
            if (bad < 5) {
                uint32_t x = 0, y = 0; memcpy(&x, &ho[i * elt], elt); memcpy(&y, &hr[i * elt], elt);
                printf("  mismatch n %zu m %zu: kernel 0x%x reference 0x%x\n", i / MO, i % MO, x, y);
            }
            ++bad;
        }
    }
    printf("%s M %d N %d K %d%s%s%s: %zu / %zu elements differ from %s\n", kname.c_str(), M, N, K, null_tok ? " ScaleTok null" : "",
           null_bias && !addc && !glu ? " bias null" : "", inplace ? " in place" : "", bad, (size_t) N * MO,
           addc ? "the exact int sum + the conversion kernel + an ADD kernel" : glu ? "the exact int sum + the conversion kernel + a GLU kernel" :
           i8 ? "the exact int sum + the conversion kernel" : "frank_v2 (scale_b 1) + the conversion kernel");
    rc = bad ? 1 : 0;
    if (i8 && sample > 0) {   // CPU, from the definition
        size_t cbad = 0;
        std::mt19937 r2(99);
        for (int t = 0; t < sample; ++t) {
            const int n = t < 64 ? (N - 1 - t % std::min(N, 8)) : (int) (r2() % N), m = t < 64 ? (MO - 1 - t / 8 % std::min(MO, 8)) : (int) (r2() % MO);
            const float s = null_tok ? s0 : hs[n], bb = null_bias ? 0.f : hbias_f[m];
            auto yv = [&](const int r) {   // the f32 product of row r
                int64_t acc = 0;
                for (int k = 0; k < K; ++k) acc += (int) (int8_t) ha[(size_t) r * K + k] * (int) (int8_t) hb[(size_t) n * K + k];
                const float d = hal[r] * (float) (int32_t) acc;   // one multiply (nothing to contract)
                return std::fmaf(d, s, 0.f);
            };
            uint32_t want = 0, got = 0;
            if (glu) {   // the CPU's expf: 1e-5 relative
                const int q = m / 2, j = m % 2;
                const float g = yv(4 * q + j), u = yv(4 * q + 2 + j);
                const double w = (double) g / (1.0 + std::exp(-(double) g)) * u;
                float gotf; memcpy(&gotf, &ho[((size_t) n * MO + m) * 4], 4);
                if (!((double) gotf == w || std::fabs(gotf - w) <= 1e-5 * std::fabs(w) + 1e-30) && !(std::isnan(gotf) && std::isnan(w))) {   // == : the same inf
                    if (cbad < 5) printf("  CPU mismatch n %d c %d: kernel %.9g definition %.9g\n", n, m, gotf, w);
                    ++cbad;
                }
                continue;
            }
            const float d = hal[m] * (float) (int32_t) [&] { int64_t acc = 0;
                for (int k = 0; k < K; ++k) acc += (int) (int8_t) ha[(size_t) m * K + k] * (int) (int8_t) hb[(size_t) n * K + k];
                return acc; }();
            if (addc) {
                const float y = std::fmaf(d, s, 0.f);
                want = fbits(y + hc[(size_t) n * M + m]);
                memcpy(&got, &ho[((size_t) n * M + m) * 4], 4);
                if (got != want && !(std::isnan(bitsf(got)) && std::isnan(bitsf(want)))) { if (cbad < 5) printf("  CPU mismatch n %d m %d: kernel 0x%x definition 0x%x\n", n, m, got, want); ++cbad; }
                continue;
            }
            if (T == "bf16") want = bf16_rne(std::fmaf(d, s, bb));
            if (T == "f16") want = f16_fma_once(d, s, bb);
            if (T == "f32") want = fbits(std::fmaf(d, s, bb));
            memcpy(&got, &ho[((size_t) n * M + m) * elt], elt);
            const bool both_nan = elt == 4 ? (std::isnan(bitsf(got)) && std::isnan(bitsf(want)))
                                           : (T == "bf16" ? (std::isnan(bf16_to_f(got)) && std::isnan(bf16_to_f(want)))
                                                          : (std::isnan(f16_to_f(got)) && std::isnan(f16_to_f(want))));
            // NaN payloads: the CPU's and the GPU's NaN rules differ (the GPU reference compares bits)
            if (got != want && !both_nan) { if (cbad < 5) printf("  CPU mismatch n %d m %d: kernel 0x%x definition 0x%x\n", n, m, got, want); ++cbad; }
        }
        printf("  CPU check of %d elements against the definition%s: %zu differ\n", sample, glu ? " (1e-5 relative)" : "", cbad);
        rc |= cbad ? 1 : 0;
    }
    }   // !nocheck
    if (reps > 0) {
        hipEvent_t e0, e1; CHECK(hipEventCreate(&e0)); CHECK(hipEventCreate(&e1));
        auto time_it = [&](auto && f) {
            for (int i = 0; i < 3; ++i) f();
            CHECK(hipEventRecord(e0)); for (int i = 0; i < reps; ++i) f(); CHECK(hipEventRecord(e1)); CHECK(hipEventSynchronize(e1));
            float ms; CHECK(hipEventElapsedTime(&ms, e0, e1)); return ms / reps;
        };
        const double flop = 2.0 * M * N * K;
        const double warm = getenv("WARM") ? atof(getenv("WARM")) : 3.0;
        const auto w0 = std::chrono::steady_clock::now();
        while (std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count() < warm) { run(); CHECK(hipDeviceSynchronize()); }
        const int rounds = getenv("ROUNDS") ? atoi(getenv("ROUNDS")) : 1;
        std::vector<float> v1, v2, v3;
        for (int r = 0; r < rounds; ++r) {   // order: kernel, frank_v2, conversion; then reversed
            float t1 = 0, t2 = 0, t3 = 0;
            const bool two = !i8 || addc || glu;
            auto f2 = [&]() { if (i8) run_unfused_gemm(); else run_ref_d(); };
            auto f3 = [&]() { if (i8) run_unfused_op(); else run_conv(); };
            if (r % 2 == 0) { t1 = time_it(run); if (two) { t2 = time_it(f2); t3 = time_it(f3); } }
            else { if (two) { t3 = time_it(f3); t2 = time_it(f2); } t1 = time_it(run); }
            v1.push_back(t1); v2.push_back(t2); v3.push_back(t3);
            printf("  round %d: kernel %.3f ms (%.1f TFLOPS)", r, t1, flop / t1 / 1e9);
            if (!i8) printf("; frank_v2 %.3f ms + conversion %.3f ms = %.3f ms", t2, t3, t2 + t3);
            if (addc || glu) printf("; frank_i8_gemm_f32 %.3f ms + %s %.3f ms = %.3f ms", t2, addc ? "ADD" : "GLU", t3, t2 + t3);
            printf("\n");
        }
        auto med = [](std::vector<float> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
        printf("  median of %d rounds: kernel %.3f ms", rounds, med(v1));
        if (!i8) printf("; frank_v2 %.3f + conversion %.3f = %.3f ms", med(v2), med(v3), med(v2) + med(v3));
        if (addc || glu) printf("; unfused %.3f + %.3f = %.3f ms", med(v2), med(v3), med(v2) + med(v3));
        printf("\n");
    }
    return rc;
}
