<img src="assets/logo.svg" alt="The frankenstein-wmma logo: a cute stitched-together monster with hair of matrix cells and two coils" width="200" align="right">

# frankenstein-wmma

Hand-modified WMMA GEMM kernels for AMD RDNA4 (`gfx1201`), fp8 e4m3 (and an int8 version).

Written by Claude (AI). Status: experimental.

## What is here

| path | what |
|---|---|
| `kernels/ref626/tensile626.s` | hipBLASLt's MT128x128x64 fp8 TN kernel, regenerated with TensileLite from hipBLASLt's own logic file (solution 626); its machine code equals the shipped kernel's |
| `kernels/ref626/frank626.s` | the same kernel with this repository's 64-byte argument layout (`tools/mkext.py`): the reference, bit-identical to hipBLASLt |
| `tools/mkv1.py` → `frank_v1` | v1: the reference's main loop without LDS — A read straight into VGPRs like B, ring buffers, no barrier; bit-identical to the reference but bound by the memory pipeline (~half speed; `docs/DESIGN-v1.md`) |
| `tools/mkv1.py --frag` → `frank_v2` | v2: v1 with A and B in the fragment layout (every load 512 consecutive bytes; `docs/ABI.md`); bit-identical, +2.4–2.9 % at the power limit; since 2026-11-29 with the wait between the two K steps of a half-block dropped (2026-12-02: no longer at a half-block's start, where the 11-29 version could give wrong sums; `docs/NOTES.md`; `--dep0` keeps every wait) |
| `tools/mkv1.py --frag --glu` → `frank_v2_glu`, `… --gelu` → `frank_v2_geglu` | v2 for the gate and up projections of a SwiGLU / GeGLU FFN as one GEMM (their weight rows interleaved), the GLU and its per-channel maximum in the epilogue; bit-identical to the two GEMMs followed by a GLU kernel (`docs/ABI.md`, "fp8 GEMM with a GLU"; `docs/NOTES.md`) |
| `… --act16` → `frank_v2_glu16`, `frank_v2_geglu16` | the two with the GLU output as f16 instead of f32, for a caller that converts it to fp8 next: value / 8, rounded to odd, clamped to ±65504; the per-channel maximum stays that of the f32 output. Bit-identical to `frank_v2_glu` / `frank_v2_geglu` followed by that conversion (`docs/ABI.md`, "fp8 GEMM with a GLU"; `docs/NOTES.md`) |
| `tools/mkepi.py` → `frank_v2_bf16`, `frank_v2_f16`, `frank_v2_i8_{bf16,f16,f32}` | v2 with an output epilogue: a per-token scale and a bias, output bf16 / f16 (/ f32), in the kernel; the fp8 ones bit-identical to v2 followed by a separate conversion kernel; the `i8` ones: the same main loop with int8 × int8 → int32 WMMAs (`docs/ABI.md`, "Output epilogue") |
| `tools/mkepi.py --addc / --glu` → `frank_v2_i8_addc`, `frank_v2_i8_glu` | the int8 f32 kernel with the residual add, or a SwiGLU's gate / up projections (interleaved) and the GLU, in its epilogue; bit-identical to the f32 kernel followed by an add / GLU kernel (`docs/ABI.md`, "The fused int8 kernels") |
| `kernels/ref540/tensile540.s`, `tools/mkbf16glu.py` → `frank_bf16_glu` | hipBLASLt's MT96x128x64 bf16 TN kernel (logic solution 540), and the same main loop with a SwiGLU's gate / up projections as one GEMM and the GLU in its epilogue: plain row-major bf16 in, the GLU's bf16 out; about 4-5 % faster than the GEMM followed by a GLU kernel (`docs/ABI.md`, "bf16 GEMM with a SwiGLU") |
| `kernels/refbss/tensile_bss.s`, `tools/mkbf16gluf32.py` → `frank_bf16_glu_f32` | hipBLASLt's bf16 → f32 kernel MT128x128x32, and the same with the gate and up weights (two separate matrices) as one GEMM and the GLU, f32 out: bit-identical to the two GEMMs and a GLU kernel, 6-10 % faster (`docs/ABI.md`, "f32 output, separate weights") |
| `docs/ABI.md` | the operation, the argument layout and the launch |
| `docs/NOTES.md` | measurements: what limits the GEMM on gfx1201 and where its energy goes |
| `test/extcheck.cpp` | bit-for-bit check against hipBLASLt or another kernel; sustained-load mode |
| `tools/mkvar.py --gsu` → `frank_v2_gsu` | v2 with hipBLASLt's split of K (GlobalSplitU) in one launch: slice count as an argument, each slice's raw sums to its own block of `D` (`docs/ABI.md`, "Split K") |
| `test/gsucheck.cpp` | hipBLASLt's split of K (GlobalSplitU > 1, the small-`M` shapes) reproduced with v2 (per-slice copies, or `frank_v2_gsu` in one launch), bit for bit (`docs/ABI.md`, "Split K") |
| `test/gelucheck.cpp` | `frank_v2_geglu` against v2 + a GLU kernel with the compiler's GELU: random GEMMs, and every one of the 2^32 floats as the gate |
| `test/epicheck.cpp` | the output-epilogue kernels bit for bit against v2 + a conversion kernel, or the exact int8 sum (+ an add / GLU kernel for the fused ones) |
| `host/frank_wmma.h`, `host/frank_wmma.cpp` | a host API for callers with f32 / f16 / bf16 activations and row-major weights: fp8 quantization straight into the fragment layout (row scales, one batch scale, optional power-of-two scales and kept channels), hipBLASLt's split of K and its post-split sum, code-object loading and launches (`docs/HOST.md`); it changes values against an f16 / int8 GEMM |
| `host/frank_ref.hpp` | the host API's numerics on the CPU (exact except the GEMM's own sum) |
| `test/hostcheck.cpp`, `test/refcheck.cpp`, `test/run-standalone-checks.sh` | the host API end to end on the GPU against the CPU reference and `frank626`; the CPU reference against brute force (no GPU); every GPU check of the host API and of the row / token tails (`docs/ABI.md`, "Row and token tails") |
| `tools/` | `mklogic.py` + `tcl.sh` (regenerate a hipBLASLt kernel's assembly), `mkext.py` (our argument layout), `ablate.py` (energy ablation variants), `embed.py` (code objects as C arrays), `build.sh` |

## Build and check

```bash
tools/build.sh                                            # build/frank626.co, frank_v1.co, frank_v2*.co, extcheck, epicheck, gsucheck,
                                                          # frank_wmma.o (host API), hostcheck, refcheck
IDX=131358 build/extcheck build/frank626.co               # the reference against hipBLASLt (gate / up shape)
REFCO=build/frank626.co build/extcheck build/frank_v1.co 5120 2048 17536
build/epicheck build/frank_v2_bf16.co frank_fp8_gemm_bf16 28672 10792 5376   # against build/frank_v2.co + a conversion kernel
build/epicheck build/frank_v2_i8_f16.co frank_i8_gemm_f16 5120 12000 5120      # against the exact int8 sum
build/refcheck                                            # the host API's CPU reference (no GPU)
build/bf16glucheck build/frank_bf16_glu.co 28672 1024 5376   # bf16 GEMM + SwiGLU against hipBLASLt + a GLU kernel; "all": every gate value
build/gelucheck build/frank_v2_geglu.co build/frank_v2.co all   # fp8 GEMM + GeGLU: every float as the gate; "15360 2048 3968": a random GEMM (F N K)
test/run-standalone-checks.sh                             # the host API and the row / token tails on the GPU
```

`ROCM_PATH` points at a ROCm with clang for `gfx1201` and hipBLASLt; regenerating a kernel with `tools/tcl.sh` also needs
hipBLASLt's sources (`HIPBLASLT_SRC`) and a Python environment for TensileLite (`TENSILE_VENV`).

## Timestamp

Some commits of `main` are timestamped: a manifest of the sha256 of the commit's `git archive` and of each of its files
carries RFC 3161 timestamps (FreeTSA, DigiCert) and an OpenTimestamps proof, in [`stamps/`](stamps/) (one folder per
commit; [`stamps/README.md`](stamps/README.md) says how to check them).  A commit cannot carry its own digest, so the
folder of a stamped commit is added by the commit right after it.  Stamped so far: `409c9fe40b24`.

## References

- E. Frantar, R. L. Castro, J. Chen, T. Hoefler, D. Alistarh, *MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large
  Language Models*, arXiv:2408.11743 (2024): weights, static during inference, reshuffled offline so that tiles lie contiguously in
  memory and load optimally into the register layout of the matrix instructions — the same principle as v2's fragment layout (v2
  applies it to both operands and reads them straight into VGPRs, without LDS).
- S. Boldo, G. Melquiond, *Emulation of a FMA and Correctly Rounded Sums: Proved Algorithms Using Rounding to Odd*, IEEE Transactions on
  Computers 57(4), 2008: rounding to odd first makes a second, coarser rounding give the correctly rounded result (the f16 GLU output).

## License

MIT (`LICENSE`). The kernels are derived from code generated by TensileLite, part of hipBLASLt (MIT, Copyright Advanced Micro
Devices, Inc.; `third_party/hipblaslt/LICENSE.md`); the changes are described in `docs/` and in the tools that make them.
