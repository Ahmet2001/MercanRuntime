# In-process Güleç codec validation — 2026-12-20

SLURM job 1720475 completed 18:03:48, exit 0:0, runtime 3m09s, H200 kolyoz26. Same checkpoints at step 4512, six prompts and 256-byte minimum target as job 1720424; both models use C++/LibTorch, BF16, preallocated KV cache and FlashAttention. Native Rust FFI replaces Python BPE/scan; lexical decode is a C++ piece table; Zemberek 0.21 is embedded through JNI (not JVM-free); no Python or codec sockets in the inference hot path.

| Mode | T previous bytes/s | T in-process bytes/s | G previous bytes/s | G in-process bytes/s | G vs T (new) |
|---|---:|---:|---:|---:|---:|
| greedy | 602.34 | 675.71 | 574.38 | 645.57 | -4.46% |
| sample | 572.07 | 646.01 | 587.21 | 687.74 | +6.46% |
| pooled | 586.83 | 660.54 | 580.78 | 666.16 | +0.85% |

Pooled throughput = sum(bytes)/sum(decode seconds). In-process run vs prior run: G +14.70% pooled (+12.39% greedy, +17.12% sample), T +12.56% pooled. Separate jobs; not a controlled codec-only latency measurement.

| Mode | T BPE/s | G BPE/s | T mean TTFT ms | G mean TTFT ms |
|---|---:|---:|---:|---:|
| greedy | 196.23 | 146.81 | 6.43 | 10.18 |
| sample | 190.20 | 158.20 | 5.39 | 9.47 |

Parity: 18/18 reference inputs; 48/48 historical traces, 2,940 units. Independently compared all 48 new and old trial keys (model, mode, repeat, prompt): identical output_hex, committed trace, byte/BPE counts, units and morph counters on every pair. Zero UTF-8 replacement characters. 208 greedy morph attempts, 0 invalid; 238 sampling attempts, 5 invalid (same fallback). Canonical validation BPB from step-4512 training checkpoints: T 1.7306547722, G 1.5178812764, 12.29% reduction; no new training or generation quality evaluation.

Limitations: pretokenized prompts, model load and output retokenization excluded. Six short prompts, batch size one, 256-byte target, 512-position capacity. Different text between architectures, repeated phrases in greedy. No general SOTA or production throughput claim. JVM remains a runtime dependency; full native morphology needs proven equivalent analysis/disambiguation and generation.

Artifacts: $GULEC_ROOT/versions/vMTP/runs/mercan_codec_native_1720475/ (aggregates.json, trials.tsv, summary.json, source).
