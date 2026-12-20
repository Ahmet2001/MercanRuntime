# Güleç native inference experiment — 2026-12-20

## Device and checkpoint
- 300M root-conditioned signed-pooling vMTP, step 4512.
- TRUBA, one NVIDIA H200 per inference job.
- Jobs: 1720372 (initial export/parity/native smoke), 1720391 (native optimized).
- Export: `$GULEC_ROOT/versions/vMTP/runs/mercan_gulec_native_1720372/gulec-vmtp-300m.pt`.
- Optimized executable: `$GULEC_ROOT/versions/vMTP/runs/mercan_gulec_fast_1720391/build/mercan-gulec`.

## Correctness
- Shared-prefix greedy parity against independent original PyTorch reference: 72/72 serialized predictions, six prompts × twelve steps; max relative hidden RMS error 0.0019235244.
- Initial native smoke: 34/34 attempted morph realizations accepted across greedy and sampling.
- Optimized greedy trace comparison: FAST_GREEDY_PARITY_PASS (same committed trace against initial and auto/JIT variants).
- Optimized smoke: greedy 15/15 and sampled 18/18 attempted morph realizations accepted.

## End-to-end decode, one prompt per mode
| Native mode | Bytes | BPE-equivalent tokens | Decode ms | Bytes/s | BPE tokens/s | TTFT ms |
|---|---:|---:|---:|---:|---:|---:|
| Fast greedy (flash/no JIT opt) | 256 | 46 | 495.471 | 516.681 | 92.841 | 22.7062 |
| Fast sample (flash/no JIT opt) | 264 | 42 | 623.832 | 423.191 | 67.3258 | 25.583 |
| Auto/JIT greedy | 256 | 46 | 3100.95 | 82.5553 | 14.8342 | 22.963 |
| Auto/JIT sample | 262 | 47 | 1942.03 | 134.911 | 24.2015 | 24.6827 |

Fast greedy was 6.26x the auto/JIT greedy rate in this job, with identical committed output. Sampling trajectories differ and speeds are descriptive, not like-for-like exact-output comparisons. Time excludes initial model load, prompt tokenization and warmup. These smoke results are not a comprehensive latency benchmark, multi-prompt comparison, or evidence of SOTA. No training was performed.

The neural path is C++/LibTorch, but tokenization and realization still use the existing Python/Rust/Java local service. The model format is TorchScript, not GGUF/.mercan. Standalone CLI only; CPU, quantization, CUDA Graph and production batching are unverified or unimplemented.
