#!/usr/bin/env bash
# CPU-only native library; C++17 plus CBLAS. No Torch or CUDA.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:-$HERE/build-cpu}"
mkdir -p "$OUT"
if [ -n "${CBLAS_LIBS:-}" ]; then
    read -ra LIBS <<< "$CBLAS_LIBS"
    read -ra FLAGS <<< "${CBLAS_CFLAGS:-}"
elif command -v pkg-config >/dev/null && pkg-config --exists openblas; then
    read -ra LIBS <<< "$(pkg-config --libs openblas)"
    read -ra FLAGS <<< "$(pkg-config --cflags openblas)"
else
    LIBS=(-lblas)
    FLAGS=()
fi
"${CXX:-c++}" -O3 -std=c++17 -ffp-contract=off -fPIC -shared -Wl,--no-undefined "${FLAGS[@]}" \
    "$HERE/cpu_runtime.cpp" "${LIBS[@]}" -o "$OUT/libmercan_gulec_encoder_cpu.so"
echo "BUILT $OUT/libmercan_gulec_encoder_cpu.so"
