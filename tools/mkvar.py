#!/usr/bin/env python3
# mkvar.py IN.s OUT.s [options]: small variants of a generated kernel (e.g. build/frank_v2.s) for measurements.
#   --cu            workgroup in CU mode (.amdhsa_workgroup_processor_mode 0): the 4 waves of a workgroup on one CU, sharing
#                   its L0 cache, instead of spread over the WGP's two CUs (the default, WGP mode)
#   --th-a TH       temporal hint of A's buffer loads (TH_LOAD_RT, NT, HT, LU, NT_RT, RT_NT, NT_HT; default unchanged: RT)
#   --th-b TH       the same for B's buffer loads
#   --prefetch N    N s_prefetch_inst_pc_rel at the kernel entry, 2 KB apart from the entry on (32 lines each), to warm the
#                   instruction cache for the prologue, the main loop and the epilogue
#   --dep N         the dependency wait between two K steps (s_wait_alu depctr_va_vdst(0) before a WMMA that reads the
#                   accumulators of the step before; expert scheduling mode) becomes depctr_va_vdst(N): the next step starts
#                   once the oldest 16 - N WMMAs of the step before are done instead of all 16 (WMMAs of one pipeline complete
#                   in order; with N <= 15 the first WMMA of the next step waits for the first of the step before, the later ones
#                   are 8 cycles apart and the latency is far below 16 x 8 cycles).  Check the results (build/extcheck).
#   --valu N        N independent dummy VALU instructions (v_xor_b32 v254, v255, v255; v254 / v255 are unused) after each of A's
#                   loads in the main loop: a lower bound of decoding narrower weights in the loop (results unchanged, the time not)
#   --ahalf         A's main-loop loads read 8 bytes per lane instead of 16 (buffer_load_b64 into the slot's first half): the bytes
#                   of 4-bit weights read in the loop (results wrong; with --valu a model of decoding MXFP4 in the loop)
#   --ldd           the row stride of D and C from a 9th argument (u32 at offset 64, kernarg segment 72 bytes) instead of M: the
#                   GEMM of a block of A's rows writes into a larger D (K1 converts and multiplies the weights in row chunks)
#   --gsu           hipBLASLt's split of K in one launch (2026-12-04): the number of slices from a 9th argument (u32 at offset 64,
#                   kernarg segment 72 bytes; 1 = no split) instead of the constant 1 of kernel info0, and the slice's first K
#                   block at 4 KB x slice (the fragment layout) instead of 64 bytes.  The kernel keeps TensileLite's split: grid
#                   = tiles x slices, slice g reads the K blocks g, g + slices, ... (the read increment is already 4 KB x
#                   slices), its own loop count and StaggerU, and writes its raw sums (no alpha, no scales) to D + g M N; the
#                   caller sums the slices as hipBLASLt's post-split kernel does (docs/ABI.md, "Split K").  Check with
#                   build/gsucheck (GSUCO=).
# The WMMA sequence and operand bytes do not change, so the results stay bit-identical (check with build/extcheck).
# Written by Claude (AI), 2026-11-29.
import re, sys

args = sys.argv[1:]
src, dst = args[0], args[1]
opt = {"cu": False, "th_a": None, "th_b": None, "prefetch": 0, "dep": None, "ldd": False, "valu": 0, "ahalf": False, "gsu": False}
i = 2
while i < len(args):
    a = args[i]
    if a == "--cu": opt["cu"] = True
    elif a == "--th-a": i += 1; opt["th_a"] = args[i]
    elif a == "--th-b": i += 1; opt["th_b"] = args[i]
    elif a == "--prefetch": i += 1; opt["prefetch"] = int(args[i])
    elif a == "--dep": i += 1; opt["dep"] = int(args[i])
    elif a == "--ldd": opt["ldd"] = True
    elif a == "--valu": i += 1; opt["valu"] = int(args[i])
    elif a == "--ahalf": opt["ahalf"] = True
    elif a == "--gsu": opt["gsu"] = True
    else: sys.exit(f"unknown option {a}")
    i += 1

L = open(src).read().split("\n")
out = []
n_a = n_b = n_dep = n_valu = 0
n_gsu = [0, 0]; gsuc = [False]
in_loop = False
def next_instr(j):   # the next line that is an instruction (skips comments, blank lines and load waits)
    while j < len(L):
        t = L[j].strip()
        if t and not t.startswith("//") and not t.startswith("s_wait_loadcnt"): return t
        j += 1
    return ""
for li, line in enumerate(L):
    if line.strip() == "label_LoopBeginL:": in_loop = True
    if line.strip() == "label_frank_nll_0:": in_loop = False
    if opt["dep"] is not None and line.strip().startswith("s_wait_alu depctr_va_vdst(0)") and next_instr(li + 1).startswith("v_wmma"):
        line = line.replace("depctr_va_vdst(0)", f"depctr_va_vdst({opt['dep']})"); n_dep += 1
    if opt["ldd"]:
        if re.search(r"^s_load_b32 s3[68], s\[sgprKernArgAddress:sgprKernArgAddress\+1\], 48 ", line):
            line = line.replace("], 48 ", "], 64 ").replace("= M", "= ldd (mkvar.py --ldd)")
        if line.strip() == ".kernarg_segment_size:       64":
            line = line.replace("64", "72")
        if line.strip().startswith(".group_segment_fixed_size:"):   # the argument list ends before it
            out.extend(["      - .name:            ldd", "        .size:            4", "        .offset:          64",
                        "        .value_kind:      by_value", "        .value_type:      u32"])
    if opt["gsu"]:
        if line.startswith("s_mov_b32 s22, 0x22200001"):
            out += ["s_load_b32 s22, s[sgprKernArgAddress:sgprKernArgAddress+1], 64                      // GSU (mkvar.py --gsu)",
                    "s_wait_kmcnt 0",
                    "s_or_b32 s22, s22, 0x22200000                 // kernel info0: StaggerU as hipBLASLt passes it, GSU from the argument"]
            n_gsu[0] += 1
            continue
        if line.strip() in ("label_GSUC_A:", "label_GSUC_B:"): gsuc[0] = True
        if line.strip() in ("label_GSUC_A_End:", "label_GSUC_B_End:"): gsuc[0] = False
        if re.match(r"s_mul_(hi_u32|i32) s1[67], 64, s\[sgprGSUSumIdx\]", line) or (gsuc[0] and re.match(r"s_mul_(hi_u32|i32) s1[67], s16, 64$", line.strip())):
            line = line.replace(", 64,", ", 0x1000,").replace(", 64", ", 0x1000") + "     // FRANK v2 --gsu: a K block is 4 KB"
            n_gsu[1] += 1
        if line.strip() == ".kernarg_segment_size:       64":
            line = line.replace("64", "72")
        if line.strip().startswith(".group_segment_fixed_size:"):
            out.extend(["      - .name:            gsu", "        .size:            4", "        .offset:          64",
                        "        .value_kind:      by_value", "        .value_type:      u32"])
    if opt["cu"] and line.strip().startswith(".amdhsa_wavefront_size32"):
        out.append(line)
        out.append("  .amdhsa_workgroup_processor_mode 0 // CU mode (mkvar.py --cu)")
        continue
    if line.startswith("buffer_load_b128") and "th:TH_LOAD_" in line:
        th = None
        if "s[sgprSrdA:" in line and opt["th_a"]: th = opt["th_a"]; n_a += 1
        if "s[sgprSrdB:" in line and opt["th_b"]: th = opt["th_b"]; n_b += 1
        if th:
            line = re.sub(r"th:TH_LOAD_[A-Z_]+", "th:TH_LOAD_" + th, line)
    if opt["ahalf"] and in_loop and line.startswith("buffer_load_b128") and "s[sgprSrdA:" in line:
        line = re.sub(r"buffer_load_b128 v\[(\d+):(\d+)\]", lambda m: f"buffer_load_b64 v[{m.group(1)}:{int(m.group(1)) + 1}]", line)
    out.append(line)
    if opt["valu"] and in_loop and line.startswith("buffer_load_b") and "s[sgprSrdA:" in line:
        out += ["v_xor_b32 v254, v255, v255                                 // dummy VALU (mkvar.py --valu)"] * opt["valu"]; n_valu += 1
    if opt["prefetch"] and line.strip() == "label_ASM_Start:":
        for k in range(opt["prefetch"]):
            # offset relative to this instruction (8 bytes each); the target ranges are approximate
            out.append(f"s_prefetch_inst_pc_rel {2048 * k - 8 * k}, null, 31                 // instruction prefetch (mkvar.py)")
open(dst, "w").write("\n".join(out))
if opt["gsu"] and n_gsu != [1, 8]: sys.exit(f"--gsu: expected 1 info0 line and 8 offset multiplies (A, B; GSUC 0 and 1; hi and lo), found {n_gsu}")
print(f"{dst}: cu={opt['cu']} A loads changed {n_a}, B loads changed {n_b}, prefetch {opt['prefetch']}, dependency waits changed {n_dep}, A loads with dummy VALU {n_valu}", file=sys.stderr)
