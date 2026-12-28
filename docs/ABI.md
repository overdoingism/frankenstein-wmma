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

## Row and token tails (v2 and the split-K kernel; added 2026-12-11)

`frank_v2` and `frank_v2_gsu` take any `M` (rows of `A`) and `N` (rows of `B`) from 1, like the reference; only `K` must be a
multiple of 64. The operands are padded to whole 64-row groups (the host API's quantizers write zeros there), and:

- reading: each lane reads its 16 bytes at a fixed offset from its workgroup's tile (128 rows of `A`, 128 of `B`: two groups
  each); the buffer descriptors' size is that of the padded operand, so a group beyond it (`M` <= 64: the tile's second group)
  reads zeros. Rows in the padding contribute only to outputs that are not stored.
- writing: TensileLite's edge code, unchanged from hipBLASLt's kernel -- the last tile in `M` (when `M % 128 != 0`) stores one
  value at a time with a bounds check on `M` and `N`; the last tile in `N` (when `N % 128 != 0`) stores 4 values (along `M`) at a
  time with a check on `N`; the other tiles store 4 values at a time (16-byte stores at 4-byte-aligned addresses when `M % 4 != 0`,
  as hipBLASLt's kernel does). hipBLASLt's logic file asserts nothing on `M` or `N` for solution 626 (`AssertFree0ElementMultiple`
  and `AssertFree1ElementMultiple` 1).
- the split-K kernel's raw sums use the same stores (TensileLite's multiple-buffer path) into `D + g M N`.

So the shapes of a projection split over several GPUs (20 or 24 rows per card), 260 / 324-row projections or token counts that
are not multiples of 16 need no other kernel. `test/run-standalone-checks.sh` checks v2 against the reference kernel and against
hipBLASLt (one pass and split) at such shapes (`M` 1 .. 8192 with 20, 24, 260, 324, 1001, `N` 1 .. 2048 with 33, 65, 683).

## fp8 GEMM with a GLU (`frank_v2_glu`, `frank_v2_geglu`, `frank_v2_glu16`, `frank_v2_geglu16`; added 2026-11-29, 12-25 and 12-28)

v2 for the gate and up projections of a SwiGLU or GeGLU FFN as one GEMM, the GLU in its epilogue (`tools/mkv1.py --frag --glu`, `--gelu` for the
GeGLU, `--act16` for f16 output). Symbol `frank_fp8_gemm`, the 64-byte arguments and the fragment layout as v2.

```
y[n][r]       = alpha_vec[r] * scale_b * sum_k A[r][k] * B[n][k]            r < M = 2F, as v2's D
v[n][2q + j]  = act(y[n][4q + j]) * y[n][4q + 2 + j]                        j = 0, 1; q < F / 2
out[n][c]     = v[n][c]                                                     f32   (glu, geglu)
              = f16_odd(clamp(v[n][c] / 8, -65504, 65504))                  f16   (glu16, geglu16)
amax[c]       = max(amax[c], max_n |v[n][c]|)                               the bits of an f32, by an atomic max of u32
```

- `act`: `silu(x) = x / (1 + expf(-x))` (glu), `gelu(x) = 0.5 x (1 + tanhf(sqrt(2/pi) x (1 + 0.044715 x x)))` (geglu), with the arithmetic of the HIP
  compiler's `expf` and `tanhf`.
- `A`: the `M = 2F` weight rows in groups of four, then in the fragment layout: rows `4q`, `4q + 1` are the gate channels `2q`, `2q + 1`, rows
  `4q + 2`, `4q + 3` the up channels `2q`, `2q + 1`. `alpha_vec` (`2F` values) in the same order.
- `D` (offset 0) is `out`: `N` dense rows of `F` values, 4 or 2 bytes each. Nothing beyond the `N` rows is written.
- `C` (offset 8) is `amax`: `F` u32, set to 0 by the caller (or to the maxima so far). It is of `v`, before the division by 8, for the f16 kernels too.
- Conditions: `F % 64 == 0`, `K % 64 == 0`, any `N` >= 1, `beta` 0; `out` below 4 GB.
- Launch: one-dimensional grid of `(2F / 128) * ceil(N / 128)` workgroups of 128 threads.
- `f16_odd`: the value cut after f16's 11 significant bits, with the last kept bit set when anything was cut (rounding to odd). Rounding such a value on
  to 9 significant bits or fewer gives the same as rounding `v` itself, so a caller that converts `out` to fp8 with a power-of-two scale gets the fp8 values
  the f32 output would have given; the exception is f16's subnormals (`|v|` below 2^-11), which are rounded to nearest from the cut value.
- A caller of the f16 kernels multiplies by 8 when it reads `out` (or puts the 8 into its next scale). The range is ±524,032 of `v`; beyond it values are
  clamped, and so is a NaN (it comes out as -65504).

Bits: `glu` and `geglu` equal v2 over the same rows followed by a GLU kernel with that `act` (`test/gelucheck.cpp` for the GeGLU: every float as the gate).
`glu16` and `geglu16` equal those followed by the conversion above. That was compared inside llama.cpp's prefill (Llama-Frankenstein's
`FRANK_KQ_BLAS_EXT_CHECK=1`), output and channel maxima, on Qwen3.8-27B (`F` 17408, `K` 5248, `N` 400, 1904 and 2048), Gemma 4 12B (`F` 15360, `K` 3968,
`N` 400, 904 and 2048) and Gemma 4 E2B (`F` 6144, `K` 1664, `N` 2048); no test program in this repository covers them.

## Output epilogue (`frank_v2_bf16`, `frank_v2_f16`, `frank_v2_i8_*`; added 2026-12-02)

v2 with an epilogue that writes the final tensor (`tools/mkepi.py`; requested for an fp8 / int8 `Linear` in a diffusion model,
where a separate kernel did the last step):

```
out[n][m] = round_T( fma( d[n][m], s_tok[n], bias[m] ) )
  fp8  (frank_fp8_gemm_T): d = alpha_vec[m] * sum_k A[m][k] B[n][k]  (+ 0)       A, B fp8 e4m3, f32 accumulation as v2
  int8 (frank_i8_gemm_T):  d = alpha_vec[m] * float(sum_k A[m][k] B[n][k])        A, B signed int8, exact int32 accumulation
```

- `T` = `bf16`, `f16` or `f32` (`f32` for the int8 kernels only); one kernel per code object, symbol as above
  (`frank_v2_bf16.co` → `frank_fp8_gemm_bf16`, `frank_v2_i8_f32.co` → `frank_i8_gemm_f32`, …).
- `A`, `B`, the fragment layout, `K % 64 == 0`, the padding of `A` and the `B` buffer to 64 rows and the launch: as v2.
  The int8 kernels use v2's main loop with `v_wmma_i32_16x16x16_iu8` (signed × signed); the operand bytes per lane are the same as
  fp8's, so the fragment layout is the same. Values -127..127 (|sum| ≤ 127² K fits int32 for K up to ~133,000).
- `out`: `T`, `N` rows of `M` values, dense (row stride `M`); only the first `N` rows are written. `M % 4 == 0`;
  `128 · M · sizeof(T) < 2^31`.
- `s_tok`: f32 per token (`N` values); null: every token takes the f32 argument `scale`.
- `bias`: `M` values of type `T` (bf16 / f16 / f32); null: +0.
- Rounding: `float(sum)` to nearest even (above 2^24 in magnitude it rounds); `alpha_vec[m] · x` one f32 rounding; then
  - `bf16`: `fma` in f32 (one rounding), then to bf16 nearest even, a NaN quieted — `__float2bfloat16(__builtin_fmaf(d, s, b))`;
  - `f16`: the exact `d · s + b` rounded once to f16 (`v_fma_mixlo_f16` / `v_fma_mixhi_f16` with f32 sources) — what the HIP
    compiler emits for `__float2half_rn(__builtin_fmaf(d, s, b))`;
  - `f32`: `fmaf(d, s, b)`.
- The fp8 kernels' `d` is exactly the f32 value `frank_v2` writes with `scale_b` = 1 (including its `+ 0`, which turns a −0 into
  +0), so `frank_v2` followed by the conversion above gives the same bits (`test/epicheck.cpp` checks both kernels this way, and
  the int8 kernels against the exact integer sum and the definition).

| offset | type | name |
|---|---|---|
| 0 | `T *` | `out` |
| 8 | `const T *` | `bias` (or null) |
| 16 | `const uint8_t *` / `const int8_t *` | `A` (fragment layout) |
| 24 | `const uint8_t *` / `const int8_t *` | `B` (fragment layout) |
| 32 | `const float *` | `alpha_vec` |
| 40 | `const float *` | `s_tok` (or null) |
| 48 | `uint32_t` | `M` |
| 52 | `uint32_t` | `N` |
| 56 | `uint32_t` | `K` |
| 60 | `float` | `scale` (the token scale when `s_tok` is null) |

### The fused int8 kernels (`frank_v2_i8_addc`, `frank_v2_i8_glu`; added 2026-12-02)

The int8 `f32` kernel with one more step of a transformer layer in its epilogue (`tools/mkepi.py --addc` / `--glu`); the same
arguments, launch and conditions as above except for offset 8, no bias, and for `glu` the output:

```
y[n][m] = fmaf(d[n][m], s_tok[n], +0)                    d as frank_i8_gemm_f32
frank_i8_gemm_f32_addc: out[n][m] = y[n][m] + C[n][m]    (the residual add: a second rounding, as an ADD after the GEMM)
frank_i8_gemm_glu:      out[n][2q + j] = silu(y[n][4q + j]) * y[n][4q + 2 + j]   (j = 0, 1; q < M / 4)
```

- `addc`: offset 8 is `C` (f32, `N` rows of `M`, row stride `M`). `C` may be `out` itself (each element is read, then written, by
  the same lane). Bit-identical to `frank_i8_gemm_f32` followed by an f32 add kernel.
- `glu`: a SwiGLU FFN's gate and up projections as one GEMM: `M = 2F` weight rows in groups of four — rows `4q`, `4q + 1` the gate
  channels `2q`, `2q + 1`, rows `4q + 2`, `4q + 3` the up channels `2q`, `2q + 1` (`alpha_vec` interleaved likewise) — and `out` the
  GLU output, f32, `N` rows of `F`, row stride `F`. `silu(x) = x / (1 + expf(-x))` with the instructions the HIP compiler emits for
  it at -O3 on gfx1201 (those of `frank_v2_glu`). Bit-identical to `frank_i8_gemm_f32` over the same rows followed by a GLU kernel
  with that `silu`. Offset 8 is unused. `M % 4 == 0`.
- `test/epicheck.cpp` checks both against the exact integer sum + the conversion + an ADD / GLU kernel (bit for bit), and against
  the definition on the CPU (the GLU within 1e-5: the CPU's `expf` is not the GPU's).

## Split K (hipBLASLt's GlobalSplitU; added 2026-12-04)

For few output tiles hipBLASLt splits K (`GSUn1`: at run time `min(floor(K / 64 / 3), floor(CUs / workgroups))`, 128 × 128
tiles, CUs as HIP reports them; e.g. `M` = 48, `N` = 2048, `K` = 5248 → 2). v2 gives the same bits as follows
(`test/gsucheck.cpp`; checked for 2 to 10 slices, `M` 32 / 48 / 96, `K` 2432 / 5120 / 5248, `beta` 0 and 1, solution 131364 —
626 with `SS0`, `SVW8` — and 131358):

- slices interleaved by the depth (TensileLite `GSUC0`): of the `nb = K / 64` K blocks, slice `g` takes blocks `g`, `g + gsu`,
  `g + 2 gsu`, …; the first `nb % gsu` slices one more. Each slice's own copy of `A` and `B` holds only its blocks, in order, in
  the fragment layout of its row length;
- per slice, v2 over that copy with `alpha_vec` 1, `scale_b` 1, `beta` 0 (its raw sums; StaggerU follows from the slice's loop
  count, as in hipBLASLt's slice);
- the post-split sum of hipBLASLt's conversion kernel, each step rounded on its own: `acc = 0; acc += P[0]; … acc += P[gsu-1];
  acc *= scale_b; acc *= alpha_vec[m]; acc += beta * C`.

`frank_v2_gsu.co` (`tools/mkvar.py --gsu`) does the slices in one launch without copies: the kernel kept TensileLite's split
(multiple buffers), only its number of slices was fixed at 1. A 9th argument (`uint32_t gsu` at offset 64, 72 bytes) sets it, the
grid is `ceil(M / 128) * ceil(N / 128) * gsu` workgroups, slice `g` starts at K block `g` (4 KB into each 64-row group) and steps
`gsu` blocks, and writes its raw sums (no `alpha_vec`, no scales, no `C`) to `D + g · M · N` (`D` dense, `M · N` floats per slice);
the caller adds the slices and applies the scales as above (`GSUCO=build/frank_v2_gsu.co build/gsucheck …`: bit-identical to
hipBLASLt for the same cases). `gsu` = 1 is v2.

## bf16 GEMM with a SwiGLU (`frank_bf16_glu`; added 2026-12-23)

hipBLASLt's bf16 MT96x128x64 TN kernel (`kernels/ref540`) with the gate and up projections of a SwiGLU FFN as one GEMM and the GLU in its
epilogue (`tools/mkbf16glu.py`). Symbol `frank_bf16_gemm_glu`. No bias.

```
y[n][m]   = bf16( sum_k A[m][k] * B[n][k] )                          m < M = 2F; rows 0 .. F-1 the gate, F .. 2F-1 the up projection
out[n][c] = bf16( float(bf16(silu(y[n][c]))) * float(y[n][F + c]) )  silu(x) = x / (1 + exp(-x)), c < F
```

- `A` (weights, `M` rows of `K`), `B` (activations, `N` rows of `K`): bf16, plain row-major, dense: no permutation, no padding.
- `out`: bf16, `N` rows of `F`, dense. Nothing is written outside of it.
- Conditions: `M % 32 == 0`, `K % 64 == 0`, any `N` >= 1; `2 M K` < 2^32 bytes, `256 F` < 2^31.
- Launch: one-dimensional grid of `ceil(M / 96) * ceil(N / 128)` workgroups of 128 threads, no dynamic LDS; `gfx1201`.

| offset | type | name |
|---|---|---|
| 0 | `bf16 *` | `out` |
| 8 | 8 bytes | 0 |
| 16 | `const bf16 *` | `A` |
| 24 | `const bf16 *` | `B` |
| 32, 40 | 8 bytes each | 0 |
| 48 | `uint32_t` | `M` (= 2F) |
| 52 | `uint32_t` | `N` |
| 56 | `uint32_t` | `K` |
| 60 | 4 bytes | 0 |

Bits: not those of hipBLASLt on the same operands. hipBLASLt's kernel starts its sum over `K` at a block that depends on the row's workgroup
(StaggerU), so there a gate row and its up row, `F` rows apart, are summed in different `K` orders; here the pair shares a workgroup and one
order. The output equals bit for bit hipBLASLt (index 107350) on `A` with its rows interleaved (16 gate rows, their 16 up rows, ...) followed
by the GLU, which is what `test/bf16glucheck.cpp` checks. Against the plain layout 0.08 % of the outputs differ in the last bit
(`M` 28672, `K` 5376, random operands), and the rms error to the exact result is the same (3.4322e-3 both). `silu` is a six-instruction sequence
whose 65,536 possible bf16 results are all equal to the formula above (`bf16glucheck CO all`).

Speed (one R9700, 240 W, `M` 28672, `N` 15041, `K` 5376, sustained): 42.5-44.7 ms, against 44.6-46.8 ms for hipBLASLt followed by a GLU
kernel (-4.3 to -5.0 %) and 43.3-45.1 ms for hipBLASLt alone (the fused kernel writes half as much).

### f32 output, separate weights (`frank_bf16_glu_f32`; added 2026-12-23)

For a caller that keeps the gate and up weights as two matrices and wants f32 out (ggml-cuda). Made from the kernel `hipblasGemmEx` runs for
bf16 x bf16 -> f32 (`kernels/refbss`) by `tools/mkbf16gluf32.py`. Symbol `frank_bf16_gemm_glu_f32`. No bias.

```
g[n][c] = sum_k G[c][k] * B[n][k] + 0,   u[n][c] = sum_k U[c][k] * B[n][k] + 0      f32
out[n][c] = x / (1 + expf(-x)) * u[n][c],  x = g[n][c]                              f32, N rows of F
```

- `G`, `U`: bf16, `F` rows of `K`, row-major, dense, anywhere within 4 GB of each other: `A` is the lower of the two addresses, `gate_off` and `up_off` the
  byte offsets of `G` and `U` from it. `B`: bf16, `N` rows of `K`.
- Conditions: `F % 64 == 0`, `K % 32 == 0`, any `N` >= 1; each offset + `2 F K` < 2^32, `512 F` < 2^31. `G` and `U` are read without a bounds check.
- Launch: one-dimensional grid of `(F / 64) * ceil(N / 128)` workgroups of 128 threads.

| offset | type | name |
|---|---|---|
| 0 | `float *` | `out` |
| 8 | 8 bytes | 0 |
| 16 | `const bf16 *` | `A` (the lower of `G`, `U`) |
| 24 | `const bf16 *` | `B` |
| 32 | `uint32_t` | `gate_off` (bytes) |
| 36 | `uint32_t` | `up_off` (bytes) |
| 40 | 8 bytes | 0 |
| 48 | `uint32_t` | `M` (= 2F) |
| 52 | `uint32_t` | `N` |
| 56 | `uint32_t` | `K` |
| 60 | 4 bytes | 0 |

Bits: those of the two `hipblasGemmEx` calls followed by ggml-cuda's GLU kernel, where these calls run that same kernel (checked for `K` 4096 .. 5376,
`F` 9728 .. 21504, `N` 96 .. 8192: `test/bf16gluf32check.cpp`): a workgroup takes 64 channels and staggers its start in `K` as the separate GEMM's
workgroup of 128 rows does. Smaller matrices or fewer tokens run other hipBLASLt kernels, which sum in another order. Speed (one R9700, 240 W, random
operands, sustained): `F` 14336, `N` 2048, `K` 4096 4.87 ms against 5.41 (-10 %); 17920, 2048, 5120 7.84 against 8.31 (-6 %).
