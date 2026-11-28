# Kernel interface

Written by Claude (AI), 2026-11-28.

Every kernel in this repository computes the same GEMM with the same argument layout, so a caller can switch kernels by loading
another code object.

## Operation

```
D[n][m] = alpha_vec[m] * scale_b * sum_k A[m][k] * B[n][k]  +  beta * C[n][m]
```

- `A`: fp8 e4m3, `M` rows of `K` bytes, dense (row stride `K`). Typically the weights.
- `B`: fp8 e4m3, `N` rows of `K` bytes, dense (row stride `K`). Typically the activations.
- `D`, `C`: f32, `N` rows of `M` values, dense (row stride `M`). `C` may be `D` itself (in-place accumulation). When `beta` is 0,
  `C` is not read; pass `D`.
- `alpha_vec`: f32 per row of `A` (`M` values). `scale_b`: one f32.
- Accumulation in f32 by the WMMA instructions; `alpha_vec` and `scale_b` are applied once to the sum, then `beta * C` is added.

This is hipBLASLt's `HIPBLAS_OP_T` × `HIPBLAS_OP_N` fp8 GEMM with `HIPBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_HOST` and a B
scale pointer, column-major `D` of `M` × `N`. The reference kernel (`kernels/ref626`) gives results bit-identical to hipBLASLt
100401's solution 131358 for that problem; the other kernels are checked against the reference.

## Arguments (64 bytes, passed with `HIP_LAUNCH_PARAM_BUFFER_POINTER`)

| offset | type | name |
|---|---|---|
| 0 | `float *` | `D` |
| 8 | `const float *` | `C` (`D` when `beta` is 0) |
| 16 | `const uint8_t *` | `A` |
| 24 | `const uint8_t *` | `B` |
| 32 | `const float *` | `alpha_vec` |
| 40 | `const float *` | `scale_b` |
| 48 | `uint32_t` | `M` |
| 52 | `uint32_t` | `N` |
| 56 | `uint32_t` | `K` |
| 60 | `float` | `beta` |

## Launch

- Kernel symbol `frank_fp8_gemm` (one kernel per code object).
- One-dimensional grid of `ceil(M / 128) * ceil(N / 128)` workgroups of 128 threads (4 waves of 32); no dynamic LDS (the kernel
  declares its own).
- Any `M`, `N`, `K` ≥ 1; edges are bounds-checked by the buffer descriptors. `K` not a multiple of 64 runs a tail loop.
- Target `gfx1201` only.

## Calling from C++

```cpp
struct args { float * d; const float * c; const uint8_t * a; const uint8_t * b; const float * alpha_vec; const float * scale_b;
              uint32_t m, n, k; float beta; };                      // static_assert(sizeof(args) == 64)
hipModule_t mod;   hipModuleLoad(&mod, "frank_v1.co");
hipFunction_t fn;  hipModuleGetFunction(&fn, mod, "frank_fp8_gemm");
args x{d, beta ? c : d, a, b, alpha_vec, scale_b, M, N, K, beta};
size_t sz = sizeof(x);
void * cfg[] = { HIP_LAUNCH_PARAM_BUFFER_POINTER, &x, HIP_LAUNCH_PARAM_BUFFER_SIZE, &sz, HIP_LAUNCH_PARAM_END };
hipModuleLaunchKernel(fn, ((M + 127) / 128) * ((N + 127) / 128), 1, 1, 128, 1, 1, 0, stream, nullptr, cfg);
```

## The fragment layout (v2, `frank_v2`)

v2 reads `A` and `B` in a permuted layout instead of row-major (`D`, `C`, the other arguments and the launch unchanged):

- Rows in groups of 64 (`A` and the `B` buffer padded to a multiple of 64 rows; the padding is read, its results discarded);
  `K` a multiple of 64 (no tail loop).
- Group `g` occupies bytes `64·K·g .. 64·K·(g+1)`; inside it, K block `b` (64 bytes of K) occupies 4 KB at `4096·b`.
- Inside a K block, 8 pieces of 512 bytes, piece `4h + j` (h = 0, 1; j = 0..3); in a piece, 16 bytes per lane `l` (0..31) at
  `16·l`: row `64g + 4·(l % 16) + j`, K bytes `64b + 32h + 16·(l / 16)` .. +15.

`test/extcheck.cpp` (`to_frag`) builds it from row-major data; with `FRAG=1` the kernel under test gets the permuted copies.
