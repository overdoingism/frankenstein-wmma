#!/usr/bin/env python3
# mkepi.py IN.s OUT.s --out bf16|f16|f32 [--i8]: v2 (IN = tools/mkv1.py --frag's output, build/frank_v2.s) with an epilogue that
# writes the final tensor: a per-token scale and a bias, output bf16, f16 or f32 (docs/ABI.md, "Output epilogue").
#   out[n][m] = round_T( fma( d[n][m], s_tok[n], bias[m] ) )
#   fp8 (default): d = alpha_vec[m] * acc + 0 -- exactly the f32 value frank_v2 writes with scale_b = 1 (frank_v2's epilogue adds its
#                  absent bias, +0, which turns a -0 into +0; kept so that the result equals frank_v2 followed by a separate
#                  conversion kernel bit for bit);
#   --i8:          the main loop's WMMAs become v_wmma_i32_16x16x16_iu8 with signed A and B (neg_lo:[1,1,0]; same operand bytes per
#                  lane, so the fragment layout is unchanged), the 128 accumulators int32; d = alpha_vec[m] * float(acc)
#                  (v_cvt_f32_i32, round to nearest even), no +0.
#   bf16: v_fma_f32, then round to nearest even to bf16 with a quieted NaN -- the instructions the HIP compiler emits for
#         __float2bfloat16(__builtin_fmaf(d, s, b)) on gfx1201, in another order: the 4 values of a store tested for NaN into 4 SGPRs
#         (s84..s87) and one wait before their selects, instead of the compiler's VCC and a wait per value (same bits; 0.4-0.6 %
#         faster in a whole GEMM); --bf16vcc keeps the compiler's order;
#   f16:  v_fma_mixlo_f16 / v_fma_mixhi_f16 with f32 sources (one rounding, from the exact d * s + b to f16) -- what the compiler emits
#         for __float2half_rn(__builtin_fmaf(d, s, b));
#   f32:  v_fma_f32.
# What changes in the input:
#   - arguments (still 64 bytes): offset 0 the output, 8 the bias (bf16 / f16 / f32 like the output, or null: +0), 40 the per-token
#     scales (f32 [N], or null: every token takes the f32 at offset 60); beta is 0 (no C);
#   - the bias goes through the input's own bias path (type 7 bf16, 4 f16, 0 f32: loaded per row, widened to f32 exactly, into LDS
#     next to alpha_vec); the B scale argument of the input is none (1.0);
#   - the epilogue of the beta-0 path: the full-tile code is rewritten and every tile goes through it (the input's edge-tile paths are
#     not branched to): the output's buffer starts at the tile's first token row and holds min(128, N - token0) rows, so a partial
#     last token tile's stores beyond N are dropped; a lane whose 4 rows lie at or beyond M stores to offset 0x80000000 (dropped);
#   - the kernel's name (frank_fp8_gemm_bf16, frank_i8_gemm_f32, ...) and the metadata's argument list.
# Unchanged: everything up to the epilogue (the main loop, its waits, the prologue's address computation) except, with --i8, the
# WMMA opcode.  M % 4 == 0 (a lane stores 4 consecutive rows), 128 * M * size(T) < 2^31; any N; K % 64 == 0 as v2.
# Written by Claude (AI), 2026-12-02.
import re, sys
args = [x for x in sys.argv[1:] if not x.startswith("--")]
opts = [x for x in sys.argv[1:] if x.startswith("--")]
OUT = next((x.split("=")[1] for x in opts if x.startswith("--out=")), None)
if OUT is None and "--out" in opts: OUT = args.pop(2)
assert OUT in ("bf16", "f16", "f32"), "--out=bf16|f16|f32"
I8 = "--i8" in opts
ELT = 4 if OUT == "f32" else 2
BIASTYPE = {"f32": 0, "f16": 4, "bf16": 7}[OUT]
NAME = f"frank_{'i8' if I8 else 'fp8'}_gemm_{OUT}"
src = open(args[0]).read().split("\n")
assert any("FRANK v2: fragment layout" in l for l in src), "input must be mkv1.py --frag's output"
assert not any("FRANK glu" in l for l in src), "not the --glu kernel"
KA = "s[sgprKernArgAddress:sgprKernArgAddress+1]"


def replace_once(old, new_lines):
    k = [i for i, l in enumerate(src) if l == old]
    assert len(k) == 1, (old, len(k))
    src[k[0]:k[0] + 1] = new_lines


# ---- name, metadata
text = "\n".join(src)
assert text.count("frank_fp8_gemm") == 7, text.count("frank_fp8_gemm")
text = text.replace("frank_fp8_gemm", NAME)
ARGS = [("out", 8, 0, "global_buffer", OUT), ("bias", 8, 8, "global_buffer", OUT), ("A", 8, 16, "global_buffer", "i8" if I8 else "fp8"),
        ("B", 8, 24, "global_buffer", "i8" if I8 else "fp8"), ("AlphaVec", 8, 32, "global_buffer", "f32"),
        ("ScaleTok", 8, 40, "global_buffer", "f32"), ("M", 4, 48, "by_value", "u32"), ("N", 4, 52, "by_value", "u32"),
        ("K", 4, 56, "by_value", "u32"), ("scale", 4, 60, "by_value", "f32")]
a0 = text.index("    .args:\n"); a1 = text.index("    .group_segment_fixed_size:")
meta = "    .args:\n"
for n_, sz, off, kind, ty in ARGS:
    meta += f"      - .name:            {n_}\n        .size:            {sz}\n        .offset:          {off}\n"
    meta += f"        .value_kind:      {kind}\n        .value_type:      {ty}\n"
    if kind == "global_buffer": meta += "        .address_space:   generic\n"
text = text[:a0] + meta + text[a1:]
text = text.replace(".amdhsa_next_free_sgpr 80 // sgprs", ".amdhsa_next_free_sgpr 96 // sgprs").replace(".sgpr_count:                 80", ".sgpr_count:                 96")
src = text.split("\n")

# ---- prologue: beta 0 in the same 8 bytes (so that the main loop keeps its address)
replace_once(f"s_load_b32 s45, {KA}, 60                      // beta",
             ["s_mov_b32 s45, 0                              // FRANK epi: beta 0 (offset 60 is the token scale used when ScaleTok is null)",
              "s_nop 0                                       // FRANK epi: the 8 bytes of the beta load"])
# ---- epilogue arguments (after the main loop): no B scale (1.0), our bias with the output's type through the input's bias path,
# our extra arguments into s80.. (free in the input: its next free SGPR is 80); 28 more bytes, taken from the alignment padding that
# follows, so that the code after it keeps its address too
replace_once(f"s_load_b64 s[50:51], {KA}, 40                 // scale B",
             ["s_mov_b64 s[50:51], 0                         // scale B: none (FRANK epi: offset 40 is ScaleTok)",
              f"s_load_b64 s[80:81], {KA}, 40                // FRANK epi: ScaleTok (f32 [N] or null)",
              f"s_load_b32 s82, {KA}, 60                     // FRANK epi: the token scale when ScaleTok is null",
              f"s_load_b64 s[88:89], {KA}, 0                 // FRANK epi: out"])
replace_once("s_mov_b64 s[58:59], 0                         // bias: none",
             [f"s_load_b64 s[58:59], {KA}, 8                  // FRANK epi: bias (null: +0)"])
replace_once("s_mov_b64 s[60:61], 0                         // bias type, bias stride",
             [f"s_mov_b32 s60, {BIASTYPE}                             // FRANK epi: bias type ({OUT})", "s_mov_b32 s61, 0                              // bias stride"])
k = src.index("s_branch label_frank_pad_epi                 // FRANK: alignment padding (228 bytes)")
assert src[k + 1:k + 8] == ["s_nop 0"] * 7
src[k:k + 8] = ["s_branch label_frank_pad_epi                 // FRANK: alignment padding (200 bytes; FRANK epi: 28 bytes above)"]

# ---- i8: the WMMA opcode (main loop, last blocks and the unused tail loop alike)
if I8:
    n = 0
    for i, l in enumerate(src):
        if l.startswith("v_wmma_f32_16x16x16_fp8_fp8 "):
            src[i] = l.replace("v_wmma_f32_16x16x16_fp8_fp8 ", "v_wmma_i32_16x16x16_iu8 ", 1).split("//")[0].rstrip() + " neg_lo:[1,1,0]"
            n += 1
    assert not any("_fp8_fp8" in l and l.startswith("v_wmma") for l in src)
    print(f"i8: {n} WMMAs")

# ---- every beta-0 tile through the full-tile code
for lab in ("label_GW_B0_FD0_VW4_GSU1_Else", "label_GW_B0_FD0_VW4_GSU1_Then"):
    replace_once(f"s_cbranch_scc1 {lab}", [f"// FRANK epi: no edge-tile path (was s_cbranch_scc1 {lab})"])

# ---- the new full-tile epilogue
VS = 208           # v208..v239: the 32 token scales of this lane
VOFF = 200         # the lane's output offset
SRD = "s[88:91]"   # the output: base (the tile's first token row), size, flags
e = ["label_GW_B0_FD0_VW4_GSU1_NonEdge:",
     f"// FRANK epi: out[n][m] = round_{OUT}(fma(d, s_tok[n], bias[m])), d = " + ("alpha_vec[m] * float(acc)" if I8 else "alpha_vec[m] * acc + 0") + ".",
     "// Lane: rows m0 .. m0 + 3 (v132), tokens n0 .. n0 + 31 (v133), store k = token n0 + k: accumulators 8 (i + 4 j) + r, k = 4 r + j.",
     "// alpha_vec and the bias (f32) of the lane's rows from LDS, as the input",
     "s_mul_i32 s8, 128, s[sgprWorkGroup0]", "v_sub_nc_u32 v143, v132, s8", "v_lshlrev_b32 v143, 0x2, v143",
     "s_wait_dscnt 0", "s_barrier_signal -1", "s_barrier_wait -1",
     "ds_load_b128 v[176:179], v143 offset:0", "ds_load_b128 v[180:183], v143 offset:512",
     "// the token scales n0 .. n0 + 31 (out of range: 0; ScaleTok null: the scale at offset 60)",
     "s_mov_b64 s[84:85], s[80:81]", "s_lshl_b32 s86, s[sgprSizeJ], 2", "s_cmp_eq_u64 s[80:81], 0", "s_cselect_b32 s86, 0, s86",
     "s_mov_b32 s87, Srd127_96", "v_lshlrev_b32 v201, 2, v133"]
for q in range(8):
    e.append(f"buffer_load_b128 v[{VS + 4 * q}:{VS + 4 * q + 3}], v201, s[84:87], null offen offset:{16 * q}")
e += [f"// the output: from token row t0 = 128 wg1, min(128, N - t0) rows of M x {ELT} bytes",
      "s_mul_i32 s92, 128, s[sgprWorkGroup1]", f"s_mul_i32 s94, s[sgprStrideD1J], {ELT}",
      "s_mul_i32 s90, s92, s94", "s_mul_hi_u32 s91, s92, s94", "s_add_u32 s88, s88, s90", "s_addc_u32 s89, s89, s91",
      "s_sub_u32 s93, s[sgprSizeJ], s92", "s_min_u32 s93, s93, 128", "s_mul_i32 s90, s93, s94", "s_mov_b32 s91, Srd127_96",
      f"// lane offset ((n0 - t0) M + m0) {ELT}; rows at or beyond M: 0x80000000 (dropped)",
      f"v_subrev_nc_u32 v{VOFF}, s92, v133", f"v_mul_lo_u32 v{VOFF}, v{VOFF}, s[sgprStrideD1J]", f"v_add_nc_u32 v{VOFF}, v{VOFF}, v132",
      f"v_lshlrev_b32 v{VOFF}, {ELT.bit_length() - 1}, v{VOFF}", "v_cmp_gt_u32 vcc_lo, s[sgprSizeI], v132", "s_wait_alu depctr_va_vcc(0)",
      f"v_cndmask_b32 v{VOFF}, 0x80000000, v{VOFF}, vcc_lo", "s_wait_loadcnt 0", "s_cmp_eq_u64 s[80:81], 0", "s_cbranch_scc0 label_frank_epi_tok"]
e += [f"v_mov_b32 v{VS + k}, s82" for k in range(32)]
e += ["label_frank_epi_tok:", "s_wait_dscnt 0"]
T = [144, 145, 146, 147]            # d (then the f32 result)
for r in range(8):
    for j in range(4):
        k = 4 * r + j
        acc = [8 * (i + 4 * j) + r for i in range(4)]
        sv = f"v{VS + k}"
        e.append(f"// store {k}: token n0 + {k}, accumulators {acc}")
        for i in range(4):
            e.append(f"v_cvt_f32_i32 v{T[i]}, v[vgprValuC+{acc[i]}]" if I8 else f"v_mul_f32 v{T[i]}, v{180 + i}, v[vgprValuC+{acc[i]}]")
        if I8:
            e += [f"v_mul_f32 v{T[i]}, v{180 + i}, v{T[i]}" for i in range(4)]
        else:
            e += [f"v_add_f32 v{T[i]}, 0, v{T[i]}" for i in range(4)]        # frank_v2's absent bias (+0)
        if OUT == "f16":
            e += [f"v_fma_mixlo_f16 v160, v{T[0]}, {sv}, v176", f"v_fma_mixhi_f16 v160, v{T[1]}, {sv}, v177",
                  f"v_fma_mixlo_f16 v161, v{T[2]}, {sv}, v178", f"v_fma_mixhi_f16 v161, v{T[3]}, {sv}, v179"]
            data = "v[160:161]"; st = "buffer_store_b64"
        else:
            e += [f"v_fma_f32 v{T[i]}, v{T[i]}, {sv}, v{176 + i}" for i in range(4)]
            if OUT == "bf16" and "--bf16vcc" in opts:
                for i in range(4):   # round to nearest even, NaN quieted (the compiler's __float2bfloat16, its instruction order)
                    x = f"v{T[i]}"
                    e += [f"v_bfe_u32 v{148 + i}, {x}, 16, 1", f"v_or_b32 v{152 + i}, 0x400000, {x}", f"v_cmp_u_f32 vcc_lo, {x}, {x}",
                          f"v_add3_u32 v{156 + i}, v{148 + i}, {x}, 0x7fff", "s_wait_alu depctr_va_vcc(0)",
                          f"v_cndmask_b32 v{156 + i}, v{156 + i}, v{152 + i}, vcc_lo"]
            elif OUT == "bf16":   # the same operations; the 4 NaN tests into s84..s87 (the token scales' SRD, no longer needed), one wait
                e += [f"v_bfe_u32 v{148 + i}, v{T[i]}, 16, 1" for i in range(4)]
                e += [f"v_or_b32 v{152 + i}, 0x400000, v{T[i]}" for i in range(4)]
                e += [f"v_cmp_u_f32_e64 s{84 + i}, v{T[i]}, v{T[i]}" for i in range(4)]
                e += [f"v_add3_u32 v{156 + i}, v{148 + i}, v{T[i]}, 0x7fff" for i in range(4)]
                e += ["s_wait_alu depctr_va_sdst(0)"]
                e += [f"v_cndmask_b32 v{156 + i}, v{156 + i}, v{152 + i}, s{84 + i}" for i in range(4)]
            if OUT == "bf16":
                e += ["v_perm_b32 v160, v157, v156, 0x07060302", "v_perm_b32 v161, v159, v158, 0x07060302"]
                data = "v[160:161]"; st = "buffer_store_b64"
            else:
                data = f"v[{T[0]}:{T[3]}]"; st = "buffer_store_b128"
        e += ["s_wait_alu depctr_va_vdst(0)", f"{st} {data}, v{VOFF}, {SRD}, null offen offset:0 scope:SCOPE_CU th:TH_STORE_RT"]
        if k < 31: e.append(f"v_add_nc_u32 v{VOFF}, s94, v{VOFF}")
e.append("s_branch label_GW_End_1")
a = src.index("label_GW_B0_FD0_VW4_GSU1_NonEdge:")
b = src.index("label_GW_B0_FD0_VW4_GSU1_NonEdgeEnd:")
src[a:b] = e
open(args[1], "w").write("\n".join(src))
print(f"{args[1]}: {NAME}, {sum(l.startswith(('buffer_store_b64', 'buffer_store_b128')) for l in e)} stores per lane")
