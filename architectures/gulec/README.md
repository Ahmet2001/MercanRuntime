# Güleç vMTP native backend (experimental v1)

This is an isolated native C++/LibTorch inference engine for the **combo_full_signed_rope_root_conditioned** model, not an ordinary single-logits Transformer plugin. The default Mercan build, NedoLM backend and ABI are unchanged.

## Supported implementation

- BF16 CUDA weights (linear matrices are cast once when exported; FP32 CST/RMS/residual arithmetic).
- Root-sign masks, deduplicated compact lexical mapping, whitespace factor and weighted morph pooling. Singleton CST embeddings are precomputed.
- Causal prefill and incremental RoPE with preallocated independent K/V cache.
- Tied first-root projection; root-conditioned count, tail-root and morphological heads.
- Greedy or temperature/top-k sampling of lexical and morph slots; counts/whitespace use MAP as in the research benchmark.
- Exact V4 IDs, persistent local tokenizer/morphology service. Invalid or ambiguous morphology falls back to the first lexical root and **that committed unit** is the next backbone input. The service never sees training labels.
- Streaming bytes, context/slot limits, and optional committed-program trace.

The tensor program runs in LibTorch from C++, not a Python neural inference loop. Export is Python; tokenizer and morphology still use the exact existing NedoTokenizer Python/native-Rust bridge and Zemberek Java service. The model is a trusted TorchScript export (`.pt`), **not yet** a self-contained GGUF/`.mercan` artifact or a drop-in `mercan run` backend. No CUDA Graphs, continuous batching, quantization, top-p, repeat penalty, or EOS detection in this initial version. The final research checkpoint does not train EOS as a global unit.

## Build

Use the same pinned PyTorch container as training on TRUBA. The standalone target doesn't need the patched llama.cpp checkout:

```sh
cd architectures/gulec
bash build.sh /path/to/build
# Alternative: cmake -S . -B build -DCMAKE_PREFIX_PATH="$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)')"
# cmake --build build --target mercan-gulec
```

The parent CMake supports `-DMERCAN_BUILD_GULEC_NATIVE=ON` (off by default).
CPU mode requires a compatible LibTorch build; export `--dtype fp32` for CPU rather than assuming native BF16 support.

## Export

```sh
python3 export_checkpoint.py /path/to/latest.pt /path/to/gulec-vmtp-300m.pt
```

The exporter rejects incompatible architectures; only model weights are exported, including the learned root conditioner and fixed sign masks. The manifest records source pack and mapping hashes, checkpoint step, architecture and precision.

## Codec

Supply the **same** NedoTokenizer assets, morph vocabulary and Java dependencies used for training. The version-local mixed V4 codec is vendored in `codec/`, copied from the immutable root-conditioned run, not imported from a mutable project tree.

```sh
mkdir -p classes
javac -encoding UTF-8 -cp "$TOKENIZER/third_party/zemberek-nlp-0.21.0/dependencies/*" -d classes codec/MixedWordRealizer.java
PYTHONPATH="$TOKENIZER/python" python3 codec_service.py --socket /tmp/gulec-codec.sock --tokenizer "$TOKENIZER" --morph "$MORPH_VOCAB" --classes classes
```

In another terminal:

```sh
/path/to/build/mercan-gulec /path/to/gulec-vmtp-300m.pt /tmp/gulec-codec.sock "Bir gün küçük bir çocuk ormanda yürürken" --temperature 0.8 --top-k 40 --units 128 --context 512
```

Use `--temperature 0` for greedy. The CUDA default is `--sdp flash --jit-opt 0`; `--sdp auto --jit-opt 1` provides the comparison configuration. Use `--warmup 12` before timing. `--bytes N` stops after at least N committed UTF-8 bytes (last unit may exceed N). `--trace FILE` records the committed canonical program and exact output bytes per step. `--ids '...' ` pretokenized prompts support matched research experiments. Statistics on stderr include prefill, first visible byte, decode time, bytes/s, re-tokenized BPE-equivalent token/s and invalid morph count; prompt tokenization / load / warmup are not timed in those decode metrics. Output bytes may be partial UTF-8 at the last lexical boundary; consumers should stream using an incremental UTF-8 decoder.

## Verification

`parity.py` uses the immutable original vMTP inference snapshot via PYTHONPATH **only in tests**. A successful verification requires close CST and backbone hidden outputs and identical greedy serialized IDs on a shared prefix trajectory. The native CLI must then build and generate actual bytes via the exact codec service. See [RESULTS.md](RESULTS.md) for verified TRUBA runs and measurements. This is experimental integration, not proof of full device/platform support or production speed.

## Additional experimental backends

- [FlashGraph decoder](native_codec/flashgraph/README.md): optional warmed CUDA Graph path; eager remains the reference default.
- [Native encoder](encoder/README.md): paired CUDA BPE/Güleç encoder benchmark with an independent bidirectional model. Uses its own pinned input schema and weights, not the vMTP decoder codec.

The optional Rust bridge manifest points at the vendored NedoTokenizer source. The original research run used the pinned training tokenizer checkout; verify its exact version and asset hashes before reproducing parity. In historical benchmark notes, `$GULEC_ROOT` denotes the research workspace; referenced runs, checkpoints, local job scripts and datasets are not included in this public repository.
