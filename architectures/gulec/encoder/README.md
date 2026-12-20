# Experimental Güleç encoder runtime

This is the standalone native C++/CUDA encoder benchmark validated on a single NVIDIA H200 (job 1720915, 2026-12-20). It shares the dedicated Güleç architecture area but is not integrated into the standard `mercan run`, `.mercan` format or pooled embedding ABI. The timed executable runs without Python; Python is used only for converting the original training checkpoints and validating reference fixtures.

## Model and backend

- K=1 V4 signed, ordered t-free CST with batch lexical deduplication and restoration; full bidirectional 10-layer Transformer, width 512, 8 heads, FFN 2048.
- Matched BPE control and Güleç checkpoints trained on 100,011,228 BPE-equivalent tokens: `bpe_full_final.pt` and `tfree_fused_full_final.pt` (source run `encoder-k1-singleton-bypass-1717869`).
- BF16 linear/FlashAttention, FP32 embeddings, residuals, norms and pooling. Custom fused CUDA CST, direct ragged ATen FlashAttention and mean pooling plus L2 normalization.
- The benchmark feeds real, aligned, pretokenized validation data. It does not handle raw-text encoding or cold model initialization in the measured window.

## Build and reproduce

Use a compatible CUDA-enabled PyTorch and CUDA toolkit; H200 verification used PyTorch 2.13.0a0+8145d630e8.nv26.06 and SM90. The private training checkpoints, aligned data, and pinned source snapshot are not distributed in this runtime repository. The exporter requires the exact encoder-training and evaluation modules from the Güleç embedding experiment; do not use the vMTP decoder tokenizer or substitute unrelated checkpoints. Set `TRAIN_SNAPSHOT`, `EVAL_SNAPSHOT`, `CHECKPOINT_DIR`, `ALIGNED_DATA` and `RESULT_DIR` to your own local inputs. The evaluation snapshot is the source of `inference_eval.py` from run `encoder-k1-inference-memory-1717891`. The manifest validation in the exporter checks the pinned aligned dataset.

```sh
cd architectures/gulec/encoder
mkdir -p "$RESULT_DIR"
PYTHONPATH="$TRAIN_SNAPSHOT:$EVAL_SNAPSHOT" python3 export_encoder.py \
  "$CHECKPOINT_DIR" "$ALIGNED_DATA" "$RESULT_DIR"
bash build.sh build
build/mercan-encoder-bench "$RESULT_DIR"
```

The exported TorchScript files are trusted local weight/fixture containers. Never load untrusted checkpoints with the exporter. `CUDA_ARCH` defaults to `sm_90`; other GPUs and PyTorch builds are unverified. The ATen internal FlashAttention operator is version-sensitive. The source code was verified in the original H200 job; this portable build wrapper has not yet been rerun outside the TRUBA container.

## Measured results

54/54 paired groups passed numerical parity against each model's trained PyTorch reference; each group used 20 alternating timing repetitions. GPU-resident input, BPE-equivalent throughput:

| Batch | BPE control tok/s | Güleç tok/s | Throughput gain |
|---:|---:|---:|---:|
| 1 | 175,751 | 176,850 | +0.6% |
| 8 | 1,064,690 | 1,293,292 | +21.5% |
| 32 | 1,112,492 | 1,638,986 | +47.3% |
| 64 | 1,139,946 | 1,612,750 | +41.5% |
| 128 | 1,171,310 | 1,660,453 | +41.8% |

Batch 1 average group-median latency: 3.16 ms BPE vs 3.14 ms Güleç; with host/device transfers, 3.21 ms vs 3.26 ms. No meaningful single-request speed victory. On the same 256 documents, BPE uses 141,000 positions and Güleç 98,719 (-30.0%). See [machine-readable results](benchmark_h200_20261220.json). These results establish speed and implementation parity within each model, not equal downstream model quality, raw-text end-to-end latency, or support for production devices.

