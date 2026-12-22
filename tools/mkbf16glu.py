#!/usr/bin/env python3
# mkbf16glu.py IN.s OUT.s: the bf16 GEMM of hipBLASLt's MT96x128x64 kernel (IN = tools/mkext.py's output for logic solution 540 of the bf16 TN
# file, kernels/ref540) with a SwiGLU in its epilogue: the gate and up projections of a SwiGLU FFN as one GEMM, the GLU written instead
# of the 2F-wide product (docs/ABI.md, "bf16 GEMM with a SwiGLU").
#   y[n][m] = bf16(sum_k A[m][k] B[n][k] + 0), m < M = 2F, as hipBLASLt writes it (no bias, alpha 1): rows 0 .. F-1 gate, F .. 2F-1 up
#   out[n][c] = bf16(float(bf16(silu(y[n][c]))) * float(y[n][F + c])), silu(x) = x / (1 + exp(-x))
# i.e. hipBLASLt's GEMM followed by PyTorch's silu(gate).mul_(up) in bf16.  A and B are plain row-major bf16 (no permutation).
# Bits: hipBLASLt's kernel starts its sum over K at a block that depends on the row's workgroup (StaggerU: wg0 & 31), so on the plain layout a gate
# row and its up row are summed in different K orders; here they share a workgroup and one order.  The result equals, bit for bit, hipBLASLt's
# on A with its rows interleaved (16 gate rows, their 16 up rows, ...); against the plain layout about 0.08 % of the outputs differ in the last
# bf16 bit (K 5376), with the same error against the exact sums (test/bf16glucheck.cpp prints both).
# How: a lane of this kernel holds one row m for 8 tokens per WMMA tile, so a gate row and its up row have to be the same lane of two tiles.
# The six tiles of 16 rows that a workgroup takes from A are read from other places: tile 2p the gate rows 48 wg0 + 16p .. +15, tile 2p + 1 the
# up rows F + the same.  Only the address computation before the loop changes; the main loop (K order, waits, LDS) is hipBLASLt's.
# silu in the epilogue: its input is a bf16 value, so 65,536 cases; six instructions (v_exp, v_rcp, one constant one ulp up) give the bits of the
# correctly computed one for all of them (test/bf16glucheck.cpp checks every value), all scaled by 2^-8 so that the reciprocal is never denormal.
# Rounding to bf16 without a NaN case: every NaN that reaches it has a zero low half (operands and results are bf16 or hardware NaNs).
# Conditions: M % 32 == 0 (F % 16 == 0), K % 64 == 0, any N >= 1, M K 2 < 2^32, 128 F 2 < 2^31.  Launch: ceil(M / 96) ceil(N / 128)
# workgroups of 128.  Written by Claude (AI), 2026-12-23.
import re, sys
src = open(sys.argv[1]).read()
assert src.count("frank_bf16_gemm") >= 5 and ".set MT0, 96" in src
src = src.replace("frank_bf16_gemm", "frank_bf16_gemm_glu")
KA = "s[sgprKernArgAddress:sgprKernArgAddress+1]"


def once(old, new):
    global src
    assert src.count(old) == 1, (src.count(old), old[:90])
    src = src.replace(old, new)


# ---- metadata
a0 = src.index("    .args:\n"); a1 = src.index("    .group_segment_fixed_size:")
meta = "    .args:\n"
for n_, sz, off, kind, ty in [("out", 8, 0, "global_buffer", "bf16"), ("reserved0", 8, 8, "by_value", "i64"), ("A", 8, 16, "global_buffer", "bf16"),
                              ("B", 8, 24, "global_buffer", "bf16"), ("reserved1", 8, 32, "by_value", "i64"), ("reserved2", 8, 40, "by_value", "i64"),
                              ("M", 4, 48, "by_value", "u32"), ("N", 4, 52, "by_value", "u32"), ("K", 4, 56, "by_value", "u32"), ("reserved3", 4, 60, "by_value", "u32")]:
    meta += f"      - .name:            {n_}\n        .size:            {sz}\n        .offset:          {off}\n        .value_kind:      {kind}\n        .value_type:      {ty}\n"
    if kind == "global_buffer": meta += "        .address_space:   generic\n"
src = src[:a0] + meta + src[a1:]
NSG = 100
src = src.replace(".amdhsa_next_free_sgpr 84 // sgprs", f".amdhsa_next_free_sgpr {NSG} // sgprs")
src = re.sub(r"\.sgpr_count: +84", f".sgpr_count:                 {NSG}", src)
assert f".amdhsa_next_free_sgpr {NSG}" in src
# ---- the prologue: C is not read (beta 0); offsets 8, 32, 40, 60 are reserved
once(f"s_load_b32 s45, {KA}, 60                      // beta", "s_mov_b32 s45, 0                              // FRANK glu: beta 0\ns_nop 0")
# ---- the rows of A
once("s_mul_hi_u32 s19, s[sgprWorkGroup0], 96\ns_mul_i32 s18, s[sgprWorkGroup0], 96\n",
     "// FRANK glu: the workgroup's gate rows start at row 48 wg0\ns_mul_hi_u32 s19, s[sgprWorkGroup0], 48\ns_mul_i32 s18, s[sgprWorkGroup0], 48\n")
old = "".join(f"s_mul_i32 s[sgprScalarGlobalReadOffsetA+{i}], s[sgprStrideA0I], {16 * (i + 1)}\n"
              f"s_lshl_b32 s[sgprScalarGlobalReadOffsetA+{i}], s[sgprScalarGlobalReadOffsetA+{i}], 1\n" for i in range(5))
S = "s[sgprScalarGlobalReadOffsetA+%d]"
once(old, "// FRANK glu: byte offsets of the tiles: up +0, gate +16, up +16, gate +32, up +32 rows (F rows = M / 2 rows of 2 K bytes = M K bytes)\n"
     f"s_mul_i32 {S % 0}, s[sgprStrideA0I], s[sgprSizeI]\ns_mul_i32 {S % 1}, s[sgprStrideA0I], 32\ns_mul_i32 {S % 3}, s[sgprStrideA0I], 64\n"
     f"s_add_u32 {S % 2}, {S % 0}, {S % 1}\ns_add_u32 {S % 4}, {S % 0}, {S % 3}\n" + "s_nop 0\n" * 6)
# ---- the epilogue: every tile through the new code
for lab in ("label_GW_B0_FD0_VW1_GSU1_Else", "label_GW_B0_FD0_VW1_GSU1_Then"):
    once(f"s_cbranch_scc1 {lab}\n", f"// FRANK glu: no edge-tile path (was s_cbranch_scc1 {lab})\n")
P = 6                       # outputs computed together
OFF = 102                   # v102..v104: the lane's output offsets of the three channel blocks
g, u, e, r, t = 110, 120, 130, 140, 150     # P registers each
SRD, HI, C, K1, K0, RB, PITCH = "s[88:91]", "s92", "s93", "s94", "s95", "s96", "s97"
E = ["label_GW_B0_FD0_VW1_GSU1_NonEdge:",
     "// FRANK glu: lane: channel c = 48 wg0 + 16 p + (lane % 16) (p = 0..2), tokens v101 + 64 b + r (b = 0, 1; r = 0..7); gate accumulator",
     "// 48 b + 16 p + r, up accumulator 48 b + 16 p + 8 + r.",
     f"s_load_b64 s[88:89], {KA}, 0                 // out",
     f"s_lshr_b32 s98, s[sgprSizeI], 1              // F",
     f"s_mov_b32 {HI}, 0xffff0000", f"s_mov_b32 {C}, 0xbfb8aa3b                       // -log2(e)", f"s_mov_b32 {K1}, 0x3b7fffff                      // 2^-8 - 1 ulp",
     f"s_mov_b32 {K0}, 0x3b800001                      // 2^-8 + 1 ulp", f"s_mov_b32 {RB}, 0x7fff",
     f"s_lshl_b32 {PITCH}, s98, 1                     // bytes of an output row",
     "s_mul_i32 s8, 128, s[sgprWorkGroup1]          // t0, the tile's first token",
     f"s_mul_i32 s90, s8, {PITCH}", f"s_mul_hi_u32 s91, s8, {PITCH}", "s_wait_kmcnt 0", "s_add_u32 s88, s88, s90", "s_addc_u32 s89, s89, s91",
     "s_sub_u32 s90, s[sgprSizeJ], s8", "s_min_u32 s90, s90, 128", f"s_mul_i32 s90, s90, {PITCH}              // the tile's rows only: later tokens are dropped", "s_mov_b32 s91, Srd127_96",
     "s_wait_dscnt 0", "s_barrier_signal -1", "s_barrier_wait -1",
     "v_and_b32 v105, 15, v[vgprSerial]", "s_mul_i32 s99, 48, s[sgprWorkGroup0]", "v_add_nc_u32 v105, s99, v105            // c of p = 0",
     "v_subrev_nc_u32 v106, s8, v101", f"v_mul_lo_u32 v106, v106, {PITCH}"]
for p in range(3):
    E += [f"v_add_nc_u32 v107, {16 * p}, v105", f"v_cmp_gt_u32 vcc_lo, s98, v107", f"v_lshl_add_u32 v{OFF + p}, v107, 1, v106", "s_wait_alu depctr_va_vcc(0)",
          f"v_cndmask_b32 v{OFF + p}, 0x80000000, v{OFF + p}, vcc_lo       // a channel at or beyond F is dropped"]
for b in range(2):
    if b == 1:
        E += [f"s_mul_i32 s8, {PITCH}, 56               // from token +8 to token +64"]
        E += [f"v_add_nc_u32 v{OFF + p}, s8, v{OFF + p}" for p in range(3)]
    for r0 in range(0, 8, 2):
        idx = [(p, r0 + j) for j in range(2) for p in range(3)]
        ga = [48 * b + 16 * p + rr for p, rr in idx]; ua = [x + 8 for x in ga]
        E.append(f"// tokens +{64 * b + r0}, +{64 * b + r0 + 1}: gate accumulators {ga}")
        for dst, acc in ((g, ga), (u, ua)):       # bf16(acc + 0), kept as the f32 with a zero low half
            E += [f"v_add_f32 v{dst + i}, 0, v[vgprValuC+{acc[i]}]" for i in range(P)]
            E += [f"v_bfe_u32 v{t + i}, v{dst + i}, 16, 1" for i in range(P)]
            E += [f"v_add3_u32 v{dst + i}, v{dst + i}, v{t + i}, {RB}" for i in range(P)]
            E += [f"v_and_b32 v{dst + i}, {HI}, v{dst + i}" for i in range(P)]
        E += [f"v_mul_f32 v{e + i}, {C}, v{g + i}" for i in range(P)]
        E += [f"v_exp_f32 v{e + i}, v{e + i}" for i in range(P)]
        E += [f"v_fma_f32 v{e + i}, v{e + i}, {K1}, {K0}" for i in range(P)]
        E += [f"v_rcp_f32 v{r + i}, v{e + i}" for i in range(P)]
        E += [f"v_mul_f32 v{g + i}, 0x3b800000, v{g + i}" for i in range(P)]
        E += [f"v_mul_f32 v{g + i}, v{g + i}, v{r + i}" for i in range(P)]
        E += [f"v_bfe_u32 v{t + i}, v{g + i}, 16, 1" for i in range(P)]
        E += [f"v_add3_u32 v{g + i}, v{g + i}, v{t + i}, {RB}" for i in range(P)]
        E += [f"v_and_b32 v{g + i}, {HI}, v{g + i}" for i in range(P)]
        E += [f"v_mul_f32 v{g + i}, v{g + i}, v{u + i}" for i in range(P)]
        E += [f"v_bfe_u32 v{t + i}, v{g + i}, 16, 1" for i in range(P)]
        E += [f"v_add3_u32 v{g + i}, v{g + i}, v{t + i}, {RB}" for i in range(P)]
        E.append("s_wait_alu depctr_va_vdst(0)")
        for j in range(2):
            for p in range(3):
                E.append(f"buffer_store_d16_hi_b16 v{g + 3 * j + p}, v{OFF + p}, {SRD}, null offen offset:0 scope:SCOPE_CU th:TH_STORE_RT")
            E += [f"v_add_nc_u32 v{OFF + p}, {PITCH}, v{OFF + p}" for p in range(3)]
E.append("s_branch label_GW_End_1")
i0 = src.index("label_GW_B0_FD0_VW1_GSU1_NonEdge:\n"); i1 = src.index("label_GW_B0_FD0_VW1_GSU1_NonEdgeEnd:\n")
src = src[:i0] + "\n".join(E) + "\n" + src[i1:]
open(sys.argv[2], "w").write(src)
print(f"{sys.argv[2]}: frank_bf16_gemm_glu, epilogue {sum(not l.startswith(('//', 'label')) for l in E)} instructions, {sum('store' in l for l in E)} stores per lane")
