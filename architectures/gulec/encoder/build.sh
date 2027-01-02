#!/usr/bin/env bash
# Build the encoder SDK and benchmark against the active CUDA-enabled PyTorch.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:-$HERE/build}"
mkdir -p "$OUT"
TORCH="$(python3 -c 'import torch,os; print(os.path.dirname(torch.__file__))')"
ABI="$(python3 -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')"
NVCC="${NVCC:-nvcc}"
CUDA_HOME="${CUDA_HOME:-$(dirname "$(dirname "$(command -v "$NVCC")")")}"
CUDA_ARCH="${CUDA_ARCH:-sm_90}"
"$NVCC" -O3 -arch="$CUDA_ARCH" --fmad=false -Xcompiler=-fPIC -c "$HERE/cst.cu" -o "$OUT/cst.o"
"${CXX:-c++}" -O2 -std=c++17 -D_GLIBCXX_USE_CXX11_ABI="$ABI" \
    -I"$TORCH/include" -I"$TORCH/include/torch/csrc/api/include" -I"$CUDA_HOME/include" \
    "$HERE/encoder.cpp" "$OUT/cst.o" -L"$TORCH/lib" -L"$CUDA_HOME/lib64" \
    -Wl,-rpath,"$TORCH/lib" -Wl,-rpath,"$CUDA_HOME/lib64" \
    -ltorch -ltorch_cpu -ltorch_cuda -lc10_cuda -lc10 -lcudart -o "$OUT/mercan-encoder-bench"
echo "BUILT $OUT/mercan-encoder-bench"

"${CXX:-c++}" -O2 -std=c++17 -fPIC -shared -D_GLIBCXX_USE_CXX11_ABI="$ABI" \
    -I"$TORCH/include" -I"$TORCH/include/torch/csrc/api/include" -I"$CUDA_HOME/include" \
    "$HERE/runtime.cpp" "$OUT/cst.o" -L"$TORCH/lib" -L"$CUDA_HOME/lib64" \
    -Wl,-rpath,"$TORCH/lib" -Wl,-rpath,"$CUDA_HOME/lib64" \
    -ltorch -ltorch_cpu -ltorch_cuda -lc10_cuda -lc10 -lcudart -o "$OUT/libmercan_gulec_encoder.so"
echo "BUILT $OUT/libmercan_gulec_encoder.so"
