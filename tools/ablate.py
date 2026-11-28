#!/usr/bin/env python3
# ablate.py IN.s OUTDIR: energy ablation variants of a GEMM kernel in this repo's layout (kernels/ref626/frank626.s = hipBLASLt's
# MT128x128x64 fp8 kernel in our argument layout).  Each variant deletes one class of instructions inside the main loop (label_LoopBeginL .. its back-branch)
# and nothing else; the WMMA work is unchanged, the results are WRONG (the WMMAs read stale operands) -- only for measuring how much
# of the GEMM's power each class costs (docs/NOTES.md).
#   v0  unchanged
#   v1  no LDS stores (A's ds_store_b128)
#   v2  no LDS stores, no LDS loads (A's ds_load_b128)
#   v3  v2 + no barrier (s_barrier_signal / s_barrier_wait)
#   v4  no A global loads (buffer_load_b128 into G2LA)
#   v5  no B global loads (buffer_load_b128 into G2LB / G2LB2)
#   v6  no global loads, no LDS, no barrier (WMMA + scalar loop control only)
# Removing loads only makes the s_wait_* counters pass sooner.  Writes OUTDIR/frank626_v<n>.co and prints the instruction counts.
# Claude (AI), 2026-11-28.
import os, re, subprocess, sys
R = os.environ.get("ROCM_PATH", os.path.expanduser("~/rocm10-venv/lib/python3.12/site-packages/_rocm_sdk_devel")) + "/lib/llvm/bin"
src = open(sys.argv[1]).read().split("\n"); out = sys.argv[2]; os.makedirs(out, exist_ok=True)
a = src.index("label_LoopBeginL:")
b = next(i for i in range(a, len(src)) if src[i].startswith("s_cbranch_scc0 label_LoopBeginL"))
P = {
    "lds_store": lambda l: l.startswith("ds_store_b128"),
    "lds_load": lambda l: l.startswith("ds_load_b128"),
    "barrier": lambda l: l.startswith(("s_barrier_signal", "s_barrier_wait")),
    "gl_a": lambda l: l.startswith("buffer_load_b128") and "G2LA" in l,
    "gl_b": lambda l: l.startswith("buffer_load_b128") and "G2LB" in l,
}
V = {0: [], 1: ["lds_store"], 2: ["lds_store", "lds_load"], 3: ["lds_store", "lds_load", "barrier"], 4: ["gl_a"], 5: ["gl_b"],
     6: ["lds_store", "lds_load", "barrier", "gl_a", "gl_b"]}
for v, drop in V.items():
    n = {k: 0 for k in drop}
    lines = []
    for i, l in enumerate(src):
        if a < i < b:
            k = next((k for k in drop if P[k](l)), None)
            if k: n[k] += 1; continue
        lines.append(l)
    s = f"{out}/frank626_v{v}.s"; o = s[:-2] + ".o"; co = s[:-2] + ".co"
    open(s, "w").write("\n".join(lines))
    subprocess.run([f"{R}/clang", "-x", "assembler", "-target", "amdgcn-amd-amdhsa", "-mcode-object-version=4", "-mcpu=gfx1201", "-c", "-o", o, s], check=True)
    subprocess.run([f"{R}/clang", "-target", "amdgcn-amd-amdhsa", "-mcpu=gfx1201", "-o", co, o], check=True)
    wm = sum(1 for l in lines[a:a + (b - a) - sum(n.values()) + 1] if l.startswith("v_wmma"))
    print(f"v{v}: removed {n or 'nothing'}; WMMA left in the loop {wm}; {co}")
