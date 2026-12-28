#!/bin/bash
# build.sh: assemble the kernels into code objects and build the test program into build/.
#   build/frank626.co  reference: hipBLASLt's MT128x128x64 fp8 TN kernel (TensileLite logic solution 626) in our argument layout
#   build/frank_v1.co  v1: the reference's main loop without LDS (tools/mkv1.py)
#   build/frank_v2.co  v2: v1 with A and B in the fragment layout (tools/mkv1.py --frag; docs/ABI.md)
#   build/frank_v2_gsu.co  v2 with hipBLASLt's split of K in one launch (tools/mkvar.py --gsu; docs/ABI.md, "Split K")
#   build/frank_v2_glu.co  v2 for a SwiGLU's gate / up weights interleaved, the GLU and its channel amax in the epilogue (--glu)
#   build/frank_v2_geglu.co  the same for a GeGLU (--glu --gelu; build/gelucheck: its GELU against the compiler's for every float)
#   build/frank_v2_{glu16,geglu16}.co  the two GLU kernels with the output / 8 as f16, rounded to odd (--act16)
#   build/frank_v2_{bf16,f16}.co, build/frank_v2_i8_{bf16,f16,f32}.co  v2 (fp8) and its iu8 version with the output epilogue: a
#                      per-token scale, a bias, output bf16 / f16 / f32 (tools/mkepi.py; docs/ABI.md, "Output epilogue")
#   build/frank_v2_i8_{addc,glu}.co  the int8 f32 kernel with the residual ADD in the epilogue, and with a SwiGLU's gate / up as one
#                      GEMM (tools/mkepi.py --addc / --glu; docs/ABI.md, "Output epilogue")
#   build/frank_bf16_glu.co  bf16: hipBLASLt's MT96x128x64 TN kernel (kernels/ref540) with a SwiGLU's gate / up as one GEMM and the GLU in the
#                      epilogue, plain row-major operands (tools/mkbf16glu.py; docs/ABI.md, "bf16 GEMM with a SwiGLU"); build/bf16glucheck
#   build/frank_bf16_glu_f32.co  the same with f32 output and the gate and up weights at two addresses, from the bf16 x bf16 -> f32 kernel
#                      (kernels/refbss; tools/mkbf16gluf32.py): bit-identical to the two separate GEMMs and the GLU; build/bf16gluf32check
#   build/extcheck     bit-for-bit comparison against hipBLASLt or another code object; sustained-load mode for power probes
#   build/epicheck     the output-epilogue kernels bit for bit against frank_v2 + a conversion kernel / the exact int8 sum
#   build/gsucheck     hipBLASLt's split of K reproduced with frank_v2 (per-slice operands + the post-split sum), bit for bit
#   build/frank_wmma.o the host API (host/frank_wmma.h, docs/HOST.md); build/frank_wmma_co.c: frank_v2.co and frank_v2_gsu.co as C
#                      arrays (tools/embed.py)
#   build/hostcheck    the host API end to end on the GPU against the CPU reference and frank626 (test/hostcheck.cpp)
#   build/refcheck     the CPU reference against brute force, and the quantization kernel's chunk code run on the CPU (no GPU)
# ROCM_PATH: a ROCm with clang for gfx1201 and hipBLASLt (default: the ROCm 10 wheel used here).  Written by Claude (AI), 2026-11-28.
set -e
cd "$(dirname "$0")/.."
ROCM_PATH=${ROCM_PATH:-$HOME/rocm10-venv/lib/python3.12/site-packages/_rocm_sdk_devel}
CL=$ROCM_PATH/lib/llvm/bin/clang
mkdir -p build
asm() { $CL -x assembler -target amdgcn-amd-amdhsa -mcode-object-version=4 -mcpu=gfx1201 -c -o build/$2.o "$1" && $CL -target amdgcn-amd-amdhsa -mcpu=gfx1201 -o build/$2.co build/$2.o; }
asm kernels/ref626/frank626.s frank626
python3 tools/mkv1.py kernels/ref626/frank626.s build/frank_v1.s
asm build/frank_v1.s frank_v1
python3 tools/mkv1.py kernels/ref626/frank626.s build/frank_v2.s --frag
asm build/frank_v2.s frank_v2
python3 tools/mkvar.py build/frank_v2.s build/frank_v2_gsu.s --gsu
asm build/frank_v2_gsu.s frank_v2_gsu
python3 tools/mkv1.py kernels/ref626/frank626.s build/frank_v2_glu.s --frag --glu
asm build/frank_v2_glu.s frank_v2_glu
python3 tools/mkv1.py kernels/ref626/frank626.s build/frank_v2_geglu.s --frag --glu --gelu
asm build/frank_v2_geglu.s frank_v2_geglu
python3 tools/mkv1.py kernels/ref626/frank626.s build/frank_v2_glu16.s --frag --glu --act16
asm build/frank_v2_glu16.s frank_v2_glu16
python3 tools/mkv1.py kernels/ref626/frank626.s build/frank_v2_geglu16.s --frag --glu --gelu --act16
asm build/frank_v2_geglu16.s frank_v2_geglu16
for t in bf16 f16; do python3 tools/mkepi.py build/frank_v2.s build/frank_v2_$t.s --out=$t; asm build/frank_v2_$t.s frank_v2_$t; done
for t in bf16 f16 f32; do python3 tools/mkepi.py build/frank_v2.s build/frank_v2_i8_$t.s --out=$t --i8; asm build/frank_v2_i8_$t.s frank_v2_i8_$t; done
for f in addc glu; do python3 tools/mkepi.py build/frank_v2.s build/frank_v2_i8_$f.s --out=f32 --i8 --$f; asm build/frank_v2_i8_$f.s frank_v2_i8_$f; done
python3 tools/mkext.py kernels/ref540/tensile540.s build/frank540.s --name frank_bf16_gemm --kinfo0 0x01200001 --kinfo1 0x08010008
python3 tools/mkbf16glu.py build/frank540.s build/frank_bf16_glu.s
asm build/frank_bf16_glu.s frank_bf16_glu
python3 tools/mkbf16gluf32.py kernels/refbss/tensile_bss.s build/frank_bf16_glu_f32.s
asm build/frank_bf16_glu_f32.s frank_bf16_glu_f32
$ROCM_PATH/bin/hipcc -O2 -std=c++17 --offload-arch=gfx1201 test/extcheck.cpp -lhipblaslt -o build/extcheck
$ROCM_PATH/bin/hipcc -O2 -std=c++17 --offload-arch=gfx1201 test/epicheck.cpp -o build/epicheck
$ROCM_PATH/bin/hipcc -O3 -std=c++17 --offload-arch=gfx1201 test/gelucheck.cpp -o build/gelucheck
$ROCM_PATH/bin/hipcc -O2 -std=c++17 --offload-arch=gfx1201 test/gsucheck.cpp -lhipblaslt -o build/gsucheck
$ROCM_PATH/bin/hipcc -O3 -std=c++17 --offload-arch=gfx1201 test/bf16gluf32check.cpp -lhipblas -o build/bf16gluf32check
$ROCM_PATH/bin/hipcc -O3 -std=c++17 --offload-arch=gfx1201 test/bf16glucheck.cpp -lhipblaslt -o build/bf16glucheck
$ROCM_PATH/bin/hipcc -O3 -std=c++17 --offload-arch=gfx1201 -Wall -Wextra -c host/frank_wmma.cpp -o build/frank_wmma.o
$ROCM_PATH/bin/hipcc -O2 -std=c++17 --offload-arch=gfx1201 -Wall -Wextra -Ihost test/hostcheck.cpp host/frank_wmma.cpp -o build/hostcheck
$CL++ -O2 -std=c++17 -Wall -Wextra -Ihost test/refcheck.cpp -o build/refcheck
printf '#include "frank_wmma.h"\nint main(void) { return frank_keep_default(2048) == 64 && frank_frag_offset(0, 0, 64) == 0 ? 0 : 1; }\n' |
  $CL -x c -std=c11 -Wall -Wextra -Werror -fsyntax-only -D__HIP_PLATFORM_AMD__ -I$ROCM_PATH/include -Ihost -   # the header is C too
python3 tools/embed.py build/frank_wmma_co.c build/frank_v2.co build/frank_v2_gsu.co
$CL -x c -std=c11 -c build/frank_wmma_co.c -o build/frank_wmma_co.o
ls -l build/frank626.co build/frank_v1.co build/frank_v2*.co build/extcheck build/epicheck build/gsucheck build/frank_wmma.o build/hostcheck build/refcheck
