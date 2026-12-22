#!/usr/bin/env python3
# mkbf16gluf32.py IN.s OUT.s: a SwiGLU FFN with bf16 weights as one GEMM, f32 out: hipBLASLt's bf16 x bf16 -> f32 kernel MT128x128x32 (IN =
# kernels/refbss/tensile_bss.s, TensileLite's code for the solution hipblasGemmEx runs for these shapes on gfx1201) with the gate and up rows
# paired and the GLU in its epilogue.  Symbol frank_bf16_gemm_glu_f32 (docs/ABI.md, "bf16 GEMM with a SwiGLU, f32 output").
#   g[n][c] = sum_k G[c][k] B[n][k] + 0,  u[n][c] = sum_k U[c][k] B[n][k] + 0        f32, c < F
#   out[n][c] = silu(g[n][c]) * u[n][c]                                              f32, silu(x) = x / (1 + expf(-x))
# Bit for bit the two GEMMs hipblasGemmEx runs on G and U, followed by ggml-cuda's GLU kernel: those kernels start their sum over K at a block that
# depends on a row's workgroup (128 rows each; StaggerU), row c in workgroup c / 128.  Here a workgroup takes 64 channels, c = 64 wg0 .. +63, so the
# stagger is computed from wg0 / 2 and every channel is summed in the order of its own separate GEMM.
# How: a lane holds four consecutive rows of A for 32 tokens; rows 4q, 4q + 1 are read from G's rows 2q, 2q + 1 and rows 4q + 2, 4q + 3 from
# U's rows 2q, 2q + 1, by the address computation before the loop alone.  G and U may lie anywhere within 4 GB of each other: the base is the lower one,
# each has a byte offset.  The main loop is unchanged.  The silu instructions are the HIP compiler's (tools/mkepi.py --glu).
# Conditions: F % 64 == 0 (a workgroup's rows all exist: A is read without a bounds check), K % 32 == 0, any N >= 1; offset + 2 F K < 2^32,
# 512 F < 2^31.  Launch: (F / 64) ceil(N / 128) workgroups of 128.  Written by Claude (AI), 2026-12-23.
import re, sys
src = open(sys.argv[1]).read()
name = re.search(r"^\.amdhsa_kernel (\S+)$", src, re.M).group(1)
src = src.replace(name, "frank_bf16_gemm_glu_f32")
KA = "s[sgprKernArgAddress:sgprKernArgAddress+1]"


def once(old, new, cnt=1):
    global src
    assert src.count(old) == cnt, (src.count(old), old[:100])
    src = src.replace(old, new)


# ---- metadata
a0 = src.index("    .args:\n"); a1 = src.index("    .group_segment_fixed_size:"); meta = "    .args:\n"
for n_, sz, off, kind, ty in [("out", 8, 0, "global_buffer", "f32"), ("reserved0", 8, 8, "by_value", "i64"), ("A", 8, 16, "global_buffer", "bf16"), ("B", 8, 24, "global_buffer", "bf16"),
                              ("gate_off", 4, 32, "by_value", "u32"), ("up_off", 4, 36, "by_value", "u32"), ("reserved1", 8, 40, "by_value", "i64"), ("M", 4, 48, "by_value", "u32"),
                              ("N", 4, 52, "by_value", "u32"), ("K", 4, 56, "by_value", "u32"), ("reserved2", 4, 60, "by_value", "u32")]:
    meta += f"      - .name:            {n_}\n        .size:            {sz}\n        .offset:          {off}\n        .value_kind:      {kind}\n        .value_type:      {ty}\n"
    if kind == "global_buffer": meta += "        .address_space:   generic\n"
src = src[:a0] + meta + src[a1:]
src, n1 = re.subn(r"\.amdhsa_next_free_sgpr \d+", ".amdhsa_next_free_sgpr 100", src); src, n2 = re.subn(r"\.sgpr_count: +\d+", ".sgpr_count:                 100", src)
src, n3 = re.subn(r"\.kernarg_segment_size: +\d+", ".kernarg_segment_size:       64", src)
assert (n1, n2, n3) == (1, 1, 1)
# ---- the prologue: our 64 bytes instead of Tensile's (as tools/mkext.py); s92, s93: the byte offsets of G and U from the base
p0 = src.index(f"s_load_b32 s20, {KA}, 0\n"); p1 = src.index("label_LoadArgsEnd:\n")
src = src[:p0] + f"""// FRANK: arguments: out 0, A 16, B 24, gate offset 32, up offset 36, M (= 2F) 48, N 52, K 56
s_load_b256 s[28:35], {KA}, 0                 // D = out, C (not read), A, B
s_load_b64 s[24:25], {KA}, 48                 // SizesFree0 = M, SizesFree1 = N
s_load_b32 s27, {KA}, 56                      // SizesSum0 = K
s_load_b32 s36, {KA}, 48                      // strideD1 (unused by this epilogue)
s_load_b32 s40, {KA}, 56                      // strideA1 = K
s_load_b32 s42, {KA}, 56                      // strideB1 = K
s_load_b64 s[92:93], {KA}, 32                 // FRANK: byte offsets of G and U
s_mov_b32 s38, 0
s_mov_b32 s45, 0                              // beta
s_mov_b32 s26, 1                              // SizesFree2 (batch count)
s_mov_b32 s37, 0                              // batch strides
s_mov_b32 s39, 0
s_mov_b32 s41, 0
s_mov_b32 s43, 0
s_mov_b32 s44, 1.0                            // alpha
s_mov_b32 s47, 1                              // ESMRuntimeSupported
s_mov_b32 s20, 1                              // gemm count
s_mov_b32 s21, 0                              // ArgType 0
s_mov_b32 s22, 0x02200001                     // kernel info0 (StaggerU, GSU) as hipBLASLt passes it for this solution
s_mov_b32 s[sgprWGM], 0x08010008              // kernel info1 (WGM, WGMXCC)
s_mov_b32 s23, 0                              // numWG (read only when WGMXCC > 1)
s_nop 0
s_nop 0
s_nop 0
s_nop 0
s_nop 0
s_nop 0
s_nop 0
""" + src[p1:]
# ---- the rows of A
once("s_mul_hi_u32 s19, s[sgprWorkGroup0], 128\ns_mul_i32 s18, s[sgprWorkGroup0], 128\n",
     "// FRANK glu: the workgroup's channels start at 64 wg0\ns_mul_hi_u32 s19, s[sgprWorkGroup0], 64\ns_mul_i32 s18, s[sgprWorkGroup0], 64\n")
once("s_mul_i32 s[sgprScalarGlobalReadOffsetA+0], s[sgprStrideA0I], 32\n", "s_mul_i32 s[sgprScalarGlobalReadOffsetA+0], s[sgprStrideA0I], 16\n")
once("s_mul_i32 s[sgprScalarGlobalReadOffsetA+1], s[sgprStrideA0I], 64\n", "s_mul_i32 s[sgprScalarGlobalReadOffsetA+1], s[sgprStrideA0I], 32\n")
once("s_mul_i32 s[sgprScalarGlobalReadOffsetA+2], s[sgprStrideA0I], 96\n", "s_mul_i32 s[sgprScalarGlobalReadOffsetA+2], s[sgprStrideA0I], 48\n")
once("v_mul_lo_u32 v6, s[sgprStrideA0I], v[0]\n", """// FRANK glu: row r = v0 of 32 -> channel 2 (r / 4) + (r & 1) of G (r & 2 == 0) or U
v_lshrrev_b32 v6, 2, v0
v_and_b32 v7, 1, v0
v_lshl_add_u32 v6, v6, 1, v7
v_mul_lo_u32 v6, s[sgprStrideA0I], v6
""")
once("v_lshlrev_b32 v[vgprGlobalReadOffsetA+0], 1, v[vgprGlobalReadOffsetA+0]\n", """v_lshlrev_b32 v[vgprGlobalReadOffsetA+0], 1, v[vgprGlobalReadOffsetA+0]
v_and_b32 v7, 2, v0
v_cmp_ne_u32 vcc_lo, 0, v7
v_mov_b32 v7, s93
s_wait_alu depctr_va_vcc(0)
v_cndmask_b32 v7, s92, v7, vcc_lo
v_add_nc_u32 v[vgprGlobalReadOffsetA+0], v[vgprGlobalReadOffsetA+0], v7
""")
# no bounds check on A (G and U are two buffers): the limit's high word stays nonzero, so the descriptor's size is the maximum
once("""s_add_u32 s[sgprShadowLimitA+0], s[sgprShadowLimitA+0], 16
s_addc_u32 s[sgprShadowLimitA+1], s[sgprShadowLimitA+1], 0
s_delay_alu instid0(SALU_CYCLE_1)
""", """s_add_u32 s[sgprShadowLimitA+0], s[sgprShadowLimitA+0], 16
s_addc_u32 s[sgprShadowLimitA+1], s[sgprShadowLimitA+1], 0
s_mov_b32 s[sgprShadowLimitA+1], 64           // FRANK glu
""")
once("s_mov_b32 s16, s[sgprWorkGroup0]\ns_branch label_staggerInputEnd\n", "s_lshr_b32 s16, s[sgprWorkGroup0], 1           // FRANK glu: the workgroup of these channels in a GEMM of G or U alone\ns_branch label_staggerInputEnd\n")
# ---- the epilogue, in place of the branch to Tensile's (after v128 = the lane's first row 128 wg0 + .., v129 = its first token)
SRD, PITCH = "s[88:91]", "s94"
SILU = [   # x / (1 + expf(-x)) as the HIP compiler emits it at -O3 for gfx1201 (ggml-cuda's op_silu), from tools/mkepi.py --glu
    "v_mul_f32 {O}, 0xbfb8aa3b, {X}", "v_cmp_nlt_f32 {S0}, 0x42ce8ed0, {X}", "v_fma_f32 {t0}, 0xbfb8aa3b, {X}, -{O}", "v_rndne_f32 {t1}, {O}", "v_fmamk_f32 {t0}, {X}, 0xb2a5705f, {t0}",
    "v_sub_f32 {O}, {O}, {t1}", "v_add_f32 {O}, {O}, {t0}", "v_cvt_i32_f32 {t0}, {t1}", "v_exp_f32 {O}, {O}", "v_ldexp_f32 {O}, {O}, {t0}", "s_wait_alu depctr_va_sdst(0)", "v_cndmask_b32 {O}, 0, {O}, {S0}",
    "v_cmp_ngt_f32 {S0}, 0xc2b17218, {X}", "s_wait_alu depctr_va_sdst(0)", "v_cndmask_b32 {O}, 0x7f800000, {O}, {S0}", "v_add_f32 {O}, 1.0, {O}", "v_div_scale_f32 {t0}, null, {O}, {O}, {X}",
    "v_div_scale_f32 {t3}, vcc_lo, {X}, {O}, {X}", "v_rcp_f32 {t1}, {t0}", "v_fma_f32 {t2}, -{t0}, {t1}, 1.0", "v_fmac_f32 {t1}, {t2}, {t1}", "v_mul_f32 {t2}, {t3}, {t1}", "v_fma_f32 {t4}, -{t0}, {t2}, {t3}",
    "v_fmac_f32 {t2}, {t4}, {t1}", "v_fma_f32 {t0}, -{t0}, {t2}, {t3}", "s_wait_alu depctr_va_vcc(0)", "v_div_fmas_f32 {t0}, {t0}, {t1}, {t2}", "v_div_fixup_f32 {O}, {t0}, {O}, {X}"]
E = [f"s_load_b64 s[88:89], {KA}, 0                  // FRANK glu: out", "s_lshl_b32 s94, s[sgprSizeI], 1               // bytes of an output row: 4 F = 2 M",
     "s_mul_i32 s8, 128, s[sgprWorkGroup1]          // the tile's first token", f"s_mul_i32 s90, s8, {PITCH}", f"s_mul_hi_u32 s91, s8, {PITCH}", "s_wait_kmcnt 0", "s_add_u32 s88, s88, s90", "s_addc_u32 s89, s89, s91",
     "s_sub_u32 s90, s[sgprSizeJ], s8", "s_min_u32 s90, s90, 128", f"s_mul_i32 s90, s90, {PITCH}                  // the tile's rows only", "s_mov_b32 s91, Srd127_96",
     "v_subrev_nc_u32 v133, s8, v129", f"v_mul_lo_u32 v133, v133, {PITCH}", "v_lshl_add_u32 v137, v128, 1, v133            // + 4 bytes x channel (row / 2)"]
for r in range(8):
    for j in range(4):
        acc = [8 * (i + 4 * j) + r for i in range(4)]
        E.append(f"// token n0 + {4 * r + j}: accumulators {acc} (gate, gate, up, up)")
        E += [f"v_add_f32 v{140 + i}, 0, v[vgprValuC+{acc[i]}]" for i in range(4)]
        o = 150 + 2 * (j % 2)
        for h in range(2):
            E += [x.format(X=f"v{140 + h}", O=f"v{o + h}", S0=f"s{84 + h}", t0="v160", t1="v161", t2="v162", t3="v163", t4="v164") for x in SILU]
            E.append(f"v_mul_f32 v{o + h}, v{o + h}, v{142 + h}")
        E += ["s_wait_alu depctr_va_vdst(0)", f"buffer_store_b64 v[{o}:{o + 1}], v137, {SRD}, null offen offset:0 scope:SCOPE_CU th:TH_STORE_RT", f"v_add_nc_u32 v137, {PITCH}, v137"]
E.append("s_getpc_b64 s[30:31]\ns_add_i32 s32, label_GW_End_1, 4\ns_add_u32 s30, s30, s32\ns_addc_u32 s31, s31, 0\ns_setpc_b64 s[30:31]")
k = src.index("s_mul_i32 s8, 128, s[sgprWorkGroup1]\ns_delay_alu instid0(NO_DEP)\nv_add_nc_u32 v129, s8, v129\ns_wait_kmcnt 0\n", src.index("label_LoadExternalEpilogueStructEnd:\n"))
k = src.index("s_wait_kmcnt 0\n", k) + len("s_wait_kmcnt 0\n")
src = src[:k] + "\n".join(E) + "\n" + src[k:]
open(sys.argv[2], "w").write(src)
print(f"{sys.argv[2]}: frank_bf16_gemm_glu_f32, epilogue {sum(not l.startswith('//') for l in E)} lines")
