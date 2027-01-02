# Gulec library core (phase 1, internal C++17)
 
This directory centralizes the existing V4 geometry and canonical program
contract. It is an internal source interface, not a new public C ABI.
 
- contracts.hpp: encoder and decoder geometry, lexical/morph ranges, canonical
  frame parsing/serialization, explicit BOS policy.
- cst.hpp: ordered morph positional weighting shared with CUDA; signed CPU
  vMTP composition with a backend-supplied normalization function.
 
The existing CPU backend validates tensor shapes, vocab hashes and mapping
indices before calling CST. The CPU profile uses FP32 pooled morph vectors;
the encoder CUDA profile preserves BF16 rounding before addition and a
different lexical layout. They are intentionally not interchangeable.
The standalone LibTorch decoder and native preview codec share frame checks,
but the exact Java/Python tokenizer service still owns analysis/realization.
This does not establish Zemberek 0.21 parity for the native 0.17 preview.
 
Run the independent synthetic test from the repository root:
 
```sh
c++ -std=c++17 -O2 tests/gulec_core_test.cpp -o /tmp/gulec_core_test
/tmp/gulec_core_test
```
 
It is also registered in MERCAN_BUILD_SDK_TESTS. Before promoting this
refactor, run existing CPU mapping/real-checkpoint tests, LibTorch decoder
shared-prefix parity and H200 encoder parity. Do not infer checkpoint parity
from synthetic arithmetic alone.
 
Next steps: make checkpoint metadata-driven model configuration explicit,
extract the encoder benchmark into an owned model/context API, implement
encoder .mercan export/load and exact raw-text codec support, and only then
expose the common embedding API. Local-attention decoder and other training
profiles require separate tensor contracts and reference fixtures.
