# Single-request inference decoder optimization — 2026-12-20

Original immutable 300M-class checkpoint preserved. Both jobs are paired within a single H200 each, same 12 Turkish prompts (six original, six question-style), matched greedy or seeded top-k, 256 output bytes minimum, lean native AOT codec; measured decode only, prompt tokenizer and load excluded. Job 1720724 stopped at export because of PyTorch API spelling, corrected in 1720725. 240 measurements in 1720725; 72 greedy measurements in 1720726. All tested variants match reference output bytes, committed IDs and counters for every same-model matched trial.

| Variant | Greedy B/s | Sample B/s | Pooled B/s | TTFT ms (excluding input encode) | Exact pairs |
|---|---:|---:|---:|---:|---:|
| transformer | 845.52 | 867.76 | 856.48 | 4.06 | reference |
| base | 822.78 | 1085.08 | 936.48 | 7.16 | reference |
| sync | 822.80 | 1080.76 | 934.87 | 6.95 | 48/48 |
| slots | 813.19 | 1102.56 | 936.65 | 6.73 | 48/48 |
| table | 818.97 | 1112.95 | 944.24 | 6.65 | 48/48 |

Slot lookup tables 82,944 bytes, conditioner lookup 47,045,376 bytes (26,253 lexical rows × 896 × BF16). Table variant improves pooled throughput only 0.83% over original Güleç and 10.25% over Transformer on these particular prompts. No significant win proven relative to reference due to normal run-to-run variance. Table variant remains experimental; not automatically deployed due to 47MB memory tradeoff. Each optimized trial matched 2,127 generated reference units across 48 trials. The GPU-only padded greedy variant below calculates all possible root/morph slots, avoids an intermediate D2H but spends more computation.

| Variant (1720726) | Greedy B/s | TTFT ms | Exact pairs |
|---|---:|---:|---:|
| base | 732.33 | 9.36 | 24/24 |
| table | 752.17 | 8.20 | 24/24 |
| device | 723.22 | 8.21 | 24/24 |

The device path is not selected; padded computation erased the synchronization benefit. Relative throughput between jobs cannot be inferred from absolute speeds because node and execution conditions differ. Generation quality was not independently scored. Native CUDA Graph experiment: job 1720798 completed. Both models use dynamic GPU position and full fixed-capacity masked attention; 192 trials. This is an experimental attention/backend change with a mandatory output parity gate. Consumer hardware and actual input tokenization still need testing.


## CUDA Graph experiment (512-position capacity)

| Variant | Greedy B/s | Sample B/s | Pooled B/s | Exact matches |
|---|---:|---:|---:|---:|
| g_base | 683.50 | 907.34 | 780.17 | 48/48 |
| g_graph | 1387.69 | 1406.41 | 1397.02 | 32/48 |
| t_base | 725.37 | 732.23 | 728.78 | 48/48 |
| t_graph | 1315.30 | 974.35 | 1119.54 | 27/48 |

Both graphs matched all 24 greedy trials, but sampling parity failed: Güleç 8/24 exact, Transformer 3/24 exact. This may be due to the masked attention backend's numerical differences; exact cause not yet established. Do not deploy by default. Graph capture/setup 4660.91 ms for first model (includes warmup; other GPU libraries may initialize), 51.25 ms for second. Thus cold one-shot speed cannot be inferred from warmed decode throughput. The graph speed is promising; next probe uses device-side sequence length with the FlashAttention operator to preserve original attention arithmetic where possible. Job 1720802.


## Exact FlashGraph experiment (1720803)

Probe 1720802 established exact random BF16 attention equality for 1..256 (sampled lengths); at 257+ some outputs differed. Therefore device-side `seqused_k` with the original FlashAttention ATen operator is used only for decode position <256 and the reference eager FlashAttention path is used afterward. Static graph cache capacity 512. 192 complete paired trials (12 prompts × 2 modes × 2 repeats × 4 variants). All 48/48 same-model trial outputs, committed traces and counters match for both variants. This is output parity on the tested prompts, not a proof of equivalence for all inputs/devices.

| Variant | Greedy B/s | Sample B/s | Pooled B/s | Exact trial matches |
|---|---:|---:|---:|---:|
| g_base | 691.24 | 1055.64 | 836.21 | 48/48 |
| g_graph | 1726.21 | 1788.45 | 1756.92 | 48/48 |
| t_base | 710.80 | 831.40 | 766.28 | 48/48 |
| t_graph | 1861.69 | 1510.11 | 1667.86 | 48/48 |

Gulec pooled 2.10x over own eager variant, 5.34% over equivalently optimized Transformer; sampling 18.43% above optimized Transformer, greedy 7.28% behind. Warm timing excludes tokenizer, loading and graph capture. Graph capture/setup 1548.61 ms for first model and 34.70 ms second model; cold single-prompt cost unresolved. Consumer GPUs untested. CLI package gated on exact parity and cold ABBA single-prompt trial: job 1720804.


## Native CLI and cold single-request smoke (1720804)

Fresh processes, same H200, same short prompt, fixed seed, ABBA eager/graph order for greedy and sample, 4 warmup steps each, 256-byte target, context 512. Model is the same verified graph export in both cases; graph flag is the only execution-path difference. Byte outputs and committed traces match across all 8 runs (each compared to its mode's first eager run). Bundle SHA256SUMS verified. Container wall clock includes substantial process/container overhead; cold first byte is measured within process and includes codec init, prompt encode, weight load, warmup and graph capture where applicable.

| Mode/path | n | Decode B/s | Mean cold first byte ms | Mean decode ms | Mean wall sec | Mean capture ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| greedy.eager | 2 | 565.21 | 7237.44 | 452.93 | 21.79 | 0.00 |
| greedy.graph | 2 | 1626.95 | 7457.73 | 157.35 | 21.58 | 1478.12 |
| sample.eager | 2 | 398.11 | 7666.23 | 648.06 | 22.14 | 0.00 |
| sample.graph | 2 | 1065.40 | 7722.78 | 242.16 | 21.70 | 1450.59 |

Warm graph latency improvement is substantial, but cold short one-shot wall time is essentially comparable; retain eager default and opt-in graph. Cold benchmark is only one prompt, and warmup=4; not representative of every client. Verified bundle: $GULEC_ROOT/versions/vMTP/runs/decoder_flashcli_1720804/bundle. External graph export: $GULEC_ROOT/versions/vMTP/runs/decoder_flashgraph_1720803/g_graph.pt. Source additionally preserved under MercanRuntime/architectures/gulec/native_codec/flashgraph. No changes to existing default runtime or original training checkpoint.
