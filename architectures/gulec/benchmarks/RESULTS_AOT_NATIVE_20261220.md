# Güleç 0.21 AOT native runtime release validation — 2026-12-20

## Implementation
Unchanged Zemberek 0.21.0 NativeMorph.java compiled to a shared machine-code library with GraalVM CE 25.0.2 (build-time Java), C API and C shim. C++ decoder and Rust BPE unchanged; no JVM, JNI, Python or sockets in tested execution. Native library contains Graal native managed runtime, not a pure Rust reimplementation. Isolated 0.17.2 Rust pilot failed input token-ID parity (213/300); never deployed. AOT full 7261883 and lean 7261901 each 300/300 exact mixed token IDs, lexical IDs and byte round-trip, 48/48 historical traces, 2940/2940 units. Lean size 24,168,864 B vs full 249,678,240 B (90.32% reduction). Lean init 242.781 ms, aggregate first-pass encode 872.412 ms, warm encode 253.209 ms. Initialization/workload boundaries differ vs prior JNI; do not infer direct parser speedup.

## Matched H200 ABBA comparison
Job 1720618 COMPLETED exit 0:0 (4m06s) kolyoz26. JNI1/AOT1/AOT2/JNI2, total 192 trials, same trained step-4512 checkpoints, prompts, seeds, 256-byte target, BF16, FlashAttention, preallocated KV cache. All 144 trial comparisons against the first run matched exact output bytes, token traces, counts and morph counters. This tests the **full** AOT library (7261883), not the lean one.

| Model/mode | JNI byte/s | AOT byte/s | AOT vs JNI |
|---|---:|---:|---:|
| G greedy | 629.57 | 624.71 | -0.77% |
| G sampling | 671.34 | 671.34 | -0.00% |
| G pooled | 649.96 | 647.38 | -0.40% |
| T greedy | 657.77 | 657.29 | -0.07% |
| T sampling | 630.35 | 637.75 | +1.17% |
| T pooled | 643.78 | 647.38 | +0.56% |

G and T pooled AOT throughput essentially identical. G mean TTFT 9.873 ms AOT vs 10.000 ms JNI; T 6.079 ms AOT vs 6.055 ms JNI. Pooled throughput sums bytes and decode time. Small differences are not evidence of meaningful throughput improvement. Prompt tokenization excluded from timed GPU decode benchmark; short prompts, batch one, no general quality/long-context claim.

## Lean CLI package
Job 1720619 COMPLETED exit 0:0, H200 kolyoz44, 1m11s. Actual CLI direct prompt encode and 256-byte greedy output without Java environment; output compared byte-for-byte to old 1720475 smoke output, exact. 630.778 byte/s single smoke (not comparable to ABBA aggregate); 46 units, all 15 attempted morphology realizations accepted. Bundled executable, Rust and AOT shared libraries, codec assets and SHA256SUMS; total ~34 MiB, model weights excluded. Existing JNI runtime untouched as rollback. Full lean ABBA benchmark not run; lean passes CPU parity and GPU CLI smoke. Runtime supported in existing PyTorch Apptainer container.

Bundle: $GULEC_ROOT/versions/vMTP/runs/aot_lean_smoke_1720619/bundle
ABBA: $GULEC_ROOT/versions/vMTP/runs/aot_bench_1720618/paired_summary.json
Repository source: MercanRuntime/architectures/gulec/native_codec/jvmless/
