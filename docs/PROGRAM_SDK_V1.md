# Structured Program SDK v1

The current custom tokenizer SDK supports flat encode and single-ID decode callbacks. Güleç uses variable-length root/morph programs per causal context position. The append-only Program ABI adds native execution and sequence-level realization without changing LFM/NedoLM/Graph ABI.

- mercan_architecture_v1.program: open/close/reset, decode a complete provider-defined program, predict a complete program, position and error.
- mercan_tokenizer_v1.program: open with model metadata, encode text to complete frames, realize a frame to bytes and return the actual accepted (possibly fallback) frame for causal decode.
- Existing registries resolve providers. Metadata includes an optional read-only byte-array view. Frames contain up to 128 serialized IDs. Existing descriptor prefixes remain valid.
- Default requires the model-declared tokenizer. A named preview override must be explicit, registered with PREVIEW and pass its model validation. No silent substitution.
- Güleç uses V4 root/morph frames and native CPU. It does not produce standard LFM logits. Base checkpoint has no trained EOS; generation must be bounded.

The standard mercan_model_load API rejects structured models with a specific diagnostic. Use mercan_program_probe/open/count/prefill/next/reset/free. Providers are linked at build time on iOS, not executed from model files.

## Verified host regression (2026-12-23)
TRUBA CPU job 7284369 used the real 1B-token FP32 artifact and statically linked Rust preview codec. Legacy SDK prefix checks and strict no-override rejection passed. 300/300 byte round-trips, 213/300 exact V4 mixed IDs, 48/48 historical traces (2,940 units), and a raw Turkish prompt with 12 generated programs passed. The 0.21 tokenizer parity gate has **not** passed. Apple compilation and device runtime are separate validation steps. Initial job 7284361 compiled the pinned Rust lock but had a host glibc/OpenMP link mismatch; container retest resolved it.


Windows x64 uses CreateFileW/CreateFileMappingW/MapViewOfFile with UTF-8 model paths and the same native program ABI. Windows CLI supports HF_TOKEN and the standard cached HF login, passing credentials over a private child-process stdin pipe (not argv). See the Windows CI smoke tests. Real checkpoint parity is a separate validation from the synthetic mapping/decoder fixture.
