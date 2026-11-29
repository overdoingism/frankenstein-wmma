// wmmalat: the latency of v_wmma_f32_16x16x16_fp8_fp8 on this GPU -- one wave, a chain of N WMMAs where each one reads the
// accumulator the one before wrote (the hardware's dependency check makes each wait for the previous result), timed with
// s_memtime / clock64 around the chain; also an independent chain of 16 accumulators (the issue rate).  Used to bound how long a
// relaxed wait between K steps (tools/mkvar.py --dep) may take: the next step's WMMA j is at least 15 WMMAs (15 x 8 cycles) after
// the step before's WMMA j.  build: hipcc -O2 --offload-arch=gfx1201 wmmalat.cpp -o wmmalat.  Written by Claude (AI), 2026-11-29.
#include <hip/hip_runtime.h>
#include <cstdio>
typedef float v8f __attribute__((ext_vector_type(8)));
typedef int v2i __attribute__((ext_vector_type(2)));
#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { printf("%s: %s\n", #x, hipGetErrorString(e_)); return 1; } } while (0)

template <int N>
__global__ void dep_chain(const v2i * a, const v2i * b, v8f * out, long long * t) {
    v2i x = a[threadIdx.x], y = b[threadIdx.x];
    v8f c = {};
    long long t0 = clock64();
    asm volatile("" ::: "memory");
    #pragma unroll
    for (int i = 0; i < N; ++i) asm volatile("v_wmma_f32_16x16x16_fp8_fp8 %0, %1, %2, %0" : "+v"(c) : "v"(x), "v"(y));
    asm volatile("s_wait_alu depctr_va_vdst(0)" ::: "memory");
    long long t1 = clock64();
    out[threadIdx.x] = c;
    if (threadIdx.x == 0) { t[0] = t1 - t0; }
}

template <int N>
__global__ void indep16(const v2i * a, const v2i * b, v8f * out, long long * t) {
    v2i x = a[threadIdx.x], y = b[threadIdx.x];
    v8f c[16] = {};
    long long t0 = clock64();
    for (int i = 0; i < N; ++i) {
        #pragma unroll
        for (int j = 0; j < 16; ++j) asm volatile("v_wmma_f32_16x16x16_fp8_fp8 %0, %1, %2, %0" : "+v"(c[j]) : "v"(x), "v"(y));
    }
    asm volatile("s_wait_alu depctr_va_vdst(0)" ::: "memory");
    long long t1 = clock64();
    v8f s = {};
    for (int j = 0; j < 16; ++j) s += c[j];
    out[threadIdx.x] = s;
    if (threadIdx.x == 0) { t[0] = t1 - t0; }
}

int main() {
    v2i * a; v2i * b; v8f * o; long long * t;
    CHECK(hipMalloc(&a, 32 * sizeof(v2i))); CHECK(hipMalloc(&b, 32 * sizeof(v2i))); CHECK(hipMalloc(&o, 32 * sizeof(v8f)));
    CHECK(hipMalloc(&t, 8));
    CHECK(hipMemset(a, 0x38, 32 * sizeof(v2i))); CHECK(hipMemset(b, 0x30, 32 * sizeof(v2i)));
    long long h = 0;
    for (int rep = 0; rep < 3; ++rep) {
        dep_chain<64><<<1, 32>>>(a, b, o, t); CHECK(hipDeviceSynchronize()); CHECK(hipMemcpy(&h, t, 8, hipMemcpyDeviceToHost));
        const long long d64 = h;
        dep_chain<256><<<1, 32>>>(a, b, o, t); CHECK(hipDeviceSynchronize()); CHECK(hipMemcpy(&h, t, 8, hipMemcpyDeviceToHost));
        const long long d256 = h;
        indep16<16><<<1, 32>>>(a, b, o, t); CHECK(hipDeviceSynchronize()); CHECK(hipMemcpy(&h, t, 8, hipMemcpyDeviceToHost));
        const long long i16 = h;
        indep16<64><<<1, 32>>>(a, b, o, t); CHECK(hipDeviceSynchronize()); CHECK(hipMemcpy(&h, t, 8, hipMemcpyDeviceToHost));
        const long long i64 = h;
        // clock64 counts the shader clock (s_memtime); per WMMA = difference of two chain lengths / their WMMA difference
        const double lat = (double) (d256 - d64) / 192.0, iss = (double) (i64 - i16) / (48.0 * 16.0);
        printf("dependent chain: %.1f counter ticks per WMMA (latency); independent 16 accumulators: %.1f per WMMA (issue); "
               "latency = %.1f x the issue interval (8 cycles: %.0f cycles)\n", lat, iss, lat / iss, 8.0 * lat / iss);
    }
    return 0;
}
