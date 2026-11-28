#!/bin/bash
# tcl.sh LOGICDIR OUTDIR: TensileCreateLibrary on our trimmed logic files (mklogic.py), keeping the generated .s in
# OUTDIR/build_tmp/*/assembly/ (Claude (AI), 2026-11-28)
set -e
export ROCM_PATH=${ROCM_PATH:-$HOME/rocm10-venv/lib/python3.12/site-packages/_rocm_sdk_devel}
export PATH=$ROCM_PATH/bin:$ROCM_PATH/lib/llvm/bin:$PATH
T=${HIPBLASLT_SRC:-$HOME/lf-work/rocm-libraries-10.0/projects/hipblaslt}/tensilelite
source ${TENSILE_VENV:-$HOME/lf-work/tensile-venv}/bin/activate   # a venv with TensileLite's requirements
export PYTHONPATH=$T:$PYTHONPATH
rm -rf "$2"; mkdir -p "$2"
cd "$2"
nice -n 19 ionice -c3 python3 $T/Tensile/bin/TensileCreateLibrary "$1" "$2" HIP --architecture=gfx1201 --keep-build-tmp --no-compress \
   --code-object-version=4 --cxx-compiler=$ROCM_PATH/lib/llvm/bin/clang++ --c-compiler=$ROCM_PATH/lib/llvm/bin/clang \
   --offload-bundler=$ROCM_PATH/lib/llvm/bin/clang-offload-bundler --assembler=$ROCM_PATH/lib/llvm/bin/clang -j 4 --no-enumerate 2>&1 | tail -40
