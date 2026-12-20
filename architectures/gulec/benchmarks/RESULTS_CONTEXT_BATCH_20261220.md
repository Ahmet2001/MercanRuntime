# Context-length benchmark — 2026-12-20

Job 1720674 completed (exit 0; H200 kolyoz26). Both exported models support 4096 positions. Same UTF-8 prompt, 3 synthetic passages, 2 greedy repeats, alternate architecture order, 128 output bytes minimum, model load and warmup excluded. Native lean AOT codec. E2E includes tokenizer, prefill and decoding. Pooled output bytes / summed measured seconds. Input bin denotes approximate maximum position count, not equal model positions. The two models generate different output content; output quality/repetition was not adjudicated. Repeated passages are not a held-out language set.

| Bin | T positions | G positions | T decode B/s | G decode B/s | T E2E B/s | G E2E B/s | G E2E change | T TTFT ms | G TTFT ms | T encode ms | G encode ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 38.3 | 26.0 | 359.73 | 455.79 | 354.09 | 438.78 | 23.92% | 5.83 | 11.75 | 0.14 | 1.71 |
| 128 | 140.0 | 88.7 | 388.08 | 614.70 | 381.83 | 575.25 | 50.66% | 5.51 | 15.28 | 0.20 | 5.72 |
| 256 | 261.0 | 162.7 | 593.40 | 504.87 | 578.15 | 471.01 | -18.53% | 5.97 | 19.18 | 0.32 | 10.10 |
| 512 | 526.0 | 327.0 | 238.58 | 152.88 | 235.96 | 147.80 | -37.36% | 6.09 | 29.39 | 0.55 | 20.08 |
| 1024 | 1037.7 | 645.0 | 292.81 | 934.59 | 289.01 | 739.56 | 155.89% | 5.83 | 37.12 | 0.73 | 29.57 |
| 2048 | 2060.0 | 1278.7 | 417.57 | 1104.22 | 406.43 | 747.73 | 83.98% | 8.51 | 57.47 | 1.07 | 48.45 |
| 3904 | 3904.7 | 2423.0 | 406.99 | 1125.77 | 388.78 | 595.31 | 53.12% | 14.93 | 104.31 | 1.95 | 91.81 |

Gulec uses fewer input positions for all bins, but native morphology encoding is substantially slower and TTFT is higher. Decoder performance depends strongly on generated content and morphology utilization; the 512 bin had zero morphology attempts. No universal inference lead demonstrated. The batch experiment 1720679 uses true vectorized backbone and primary root/count heads with per-row local variable-slot heads, identical prompt replicated per batch, greedy decoding, batch 1/4/16/32, limited to static batching. Export/reference check: G and T 24/24 batch=1 greedy decisions and 96/96 batch=4 greedy decisions; max hidden relative errors batch=1 zero, batch=4 0.000498 G and 0.001100 T. First batch benchmark failed due to C++ device member initialization order; corrected benchmark job 1720682 completed. The same exported weight files were reused.


## Static batch benchmark (1720682)

Same H200 within each paired experiment; three short prompts (actual Transformer 10–15 positions) or three ~1k BPE repeated passages, duplicated in each batch (not heterogeneous serving); 2 greedy repeats. 128 bytes/request; actual batched tensor backbone and primary root/length heads. Codec executes sequentially per request; local variable-length slot heads are per-row. Pooled aggregate throughput, not per-user throughput. Model loads excluded. Batch size is static and no re-use of finished rows.

| Input bin / batch | T decode B/s | G decode B/s | T E2E B/s | G E2E B/s | G E2E change | T mean TTFT ms | G mean TTFT ms | T tokenizer ms/batch | G tokenizer ms/batch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32/1 | 447.97 | 673.76 | 438.81 | 640.13 | 45.88 | 6.08 | 10.76 | 0.05 | 0.76 |
| 32/4 | 1777.35 | 2742.51 | 1740.71 | 2590.26 | 48.80 | 6.18 | 11.74 | 0.09 | 2.17 |
| 32/16 | 7140.61 | 10314.37 | 7002.89 | 9523.85 | 36.00 | 5.77 | 17.57 | 0.20 | 7.84 |
| 32/32 | 14247.65 | 20652.25 | 13963.89 | 18453.77 | 32.15 | 6.00 | 25.34 | 0.37 | 15.30 |
| 1024/1 | 227.98 | 593.21 | 225.18 | 489.92 | 117.56 | 7.11 | 47.28 | 0.94 | 37.56 |
| 1024/4 | 914.64 | 2317.88 | 892.59 | 1305.02 | 46.21 | 14.01 | 176.90 | 3.07 | 164.24 |
| 1024/16 | 5577.23 | 13282.49 | 4970.87 | 3730.53 | -24.95 | 45.00 | 406.63 | 7.28 | 369.11 |
| 1024/32 | 8955.01 | 24223.00 | 7521.47 | 4289.73 | -42.97 | 87.49 | 809.03 | 14.47 | 736.53 |

Conclusion: shorter prompts show an E2E gain at all tested batch sizes; the longer-prompt E2E lead reverses at B16/B32 despite faster decoding. Parallel morphology encoding and batched local variable-slot decoding are logical optimization targets. No production serving or generation-quality claim.
