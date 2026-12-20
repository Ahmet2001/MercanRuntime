#!/usr/bin/env bash
# Build against the currently active PyTorch distribution (CPU or CUDA).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:-$HERE/build}"
mkdir -p "$OUT"
mapfile -t CONF < <(python3 - <<'PY'
import torch
from pathlib import Path
p=Path(torch.__file__).resolve().parent
print(p/"include");print(p/"lib");print(int(torch.compiled_with_cxx11_abi()));print(int(torch.version.cuda is not None))
PY
)
INC="${CONF[0]}";LIB="${CONF[1]}";ABI="${CONF[2]}";CUDA="${CONF[3]}"
EXTRA=()
CODECFLAGS=()
if [ "${GULEC_INPROCESS_CODEC:-0}" = 1 ]; then
  : "${GULEC_JNI_HOME:?Set Java JDK directory}"
  CODECFLAGS=(-DGULEC_INPROCESS_CODEC -I"$GULEC_JNI_HOME/include" -I"$GULEC_JNI_HOME/include/linux" -ldl)
fi
if [ "$CUDA" = 1 ]; then EXTRA=(-ltorch_cuda -lc10_cuda); fi
"${CXX:-c++}" -std=c++17 -O2 -DNDEBUG -D_GLIBCXX_USE_CXX11_ABI="$ABI" -I"$INC" -I"$INC/torch/csrc/api/include" "$HERE/inference.cpp" -L"$LIB" -Wl,-rpath,"$LIB" -Wl,--no-as-needed -ltorch -ltorch_cpu -lc10 "${EXTRA[@]}" "${CODECFLAGS[@]}" -o "$OUT/mercan-gulec"
echo "BUILT $OUT/mercan-gulec"
