# Experimental Güleç encoder runtime

The historical native C++/CUDA encoder benchmark was validated on a single NVIDIA H200 (job 1720915, 2026-12-20). The experimental encoder SDK now shares its CUDA model implementation and adds a dedicated C ABI and data-only .mercan loader. The new SDK passed real-checkpoint parity on H200 in job 1751780; it is not the legacy pooled text embedding ABI. Python is used for export and validation, not neural inference.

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


## Experimental encoder SDK (pretokenized CUDA profile)

The supported profile is the historical signed, ordered, T-free 512-wide
encoder. It uses its own table layout: 32,001 lexical rows and 338 morph
rows (row 0 is morph padding; wire morph IDs 0..336 are mapped to 1..337).
No projection or task-specific embedding head is silently synthesized.

```sh
bash build.sh build
python3 export_mercan.py /trusted/native_weights.pt /aligned/manifest.json build/encoder.mercan
python3 test_runtime.py build/libmercan_gulec_encoder.so build/encoder.mercan /trusted/fixtures-dir --all
```

The exporter validates the pinned V4 tokenizer identities, shapes and dtypes,
records source hashes and writes non-executable GGUF v3 tensors. Do not load
untrusted TorchScript packs in the exporter or tests. A .mercan artifact is
loaded directly by the new C ABI without TorchScript execution or a Python loop.

See [mercan_gulec_encoder.h](mercan_gulec_encoder.h) for load, embed and free.
The model owns GPU weights; document offsets delimit separate attention
sequences. The API returns a mean-pooled L2-normalized 512-dimensional vector
per document. It accepts the exact tokenizer's precomputed root/morph IDs,
preserves word positions while deduplicating CST computation, and rejects
malformed inputs, unsupported model profiles and unavailable CUDA devices.
The conservative runtime limits are 4096 positions/document and 131072
positions/batch; neither is a claim about the training context.

This is a separate experimental shared library, not yet installed by default
Mercan builds. It does not accept raw strings, substitute the decoder's native
0.17 preview analyzer, support CPU/Metal, or automatically load arbitrary
later FMRD/embedding fine-tuned checkpoints. Those need separately verified
tensor/pooling/codec contracts. The historical speed numbers above are from
the original benchmark, not measurements of this API.

## Verified SDK run (2027-01-02)

- TRUBA job 1751780, H200, source commit 827c0e95158ebb84ad4d96bf5b903d7e883b9033, COMPLETED in 148 seconds.
- Shared core synthetic tests and native CUDA build passed.
- Data-only .mercan export and C ABI load/embed passed 54/54 historical reference groups.
- Worst per-document relative L2 embedding error: 0.0006559611647389829.
- Rejected malformed root counts and undersized output buffers. Original paired benchmark also passed.
- Model SHA-256: 0df1b9a2830aaf6dc1aee8978d47d24b78d2d2441b8bceb6bd7be2f57d482999.
- Shared library SHA-256: cddef051c90a2aa769cdf7672cae04db79755e193bad638697d59ad477ffd9ae.
- First run 1751736 failed at compile because a global sync() name conflicted with POSIX unistd.h; fixed in 827c0e9.

These are pretokenized reference fixtures for the historical profile. No raw-text
codec parity, latest encoder profile, CPU/Metal or production packaging claim
is made. The generated artifacts are retained in the private research workspace;
they have not been published.

## Exact codec service route (experimental, integration test pending)
The existing Zemberek 0.21 local service now exposes ENCODER_MANIFEST and ENCODER_ENC. The latter preserves the original codec's byte round-trip and applies the historical encoder alignment policy: split a surface program at internal lexical IDs with a unique space-prefixed/bare pair. Morphological programs with internal paired-space IDs are rejected. This is separate from decoder ENC and does not factor or remap the original lexical IDs. See codec/encoder_units.py. EthosoftLib consumes this explicitly selected trusted service; the native C ABI remains pretokenized and independent of Python/Java. TRUBA job 1751830 tests the raw-text route and both SDKs against the reference fixture. No raw-text parity claim is made before its result.

H200 job 1751830 completed the historical encoder cross-SDK test: 54/54 reference groups, four raw-text examples, maximum relative L2 error 0.0006559612 native and 0.0007072095 HF. Raw-text native/HF error 0.0019447574. This is limited to tested examples and the historical profile. The converter now accepts strict safetensors releases without executing model code. For the 20.838B-token FMRD student, conversion and independent source-model comparison are scheduled in job 1751858. Runtime stays inference-only.
