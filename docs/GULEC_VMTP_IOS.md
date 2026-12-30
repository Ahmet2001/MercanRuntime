# Gulec vMTP experimental iPhone CPU backend

This is separate from the existing LFM3/NedoLM chat runtime and the K1 encoder. It opens the FP32 GGUF-v3 Mercan profile `experimental.cpu.pretokenized.fp32.v1` (291,480,048 parameters; 28 layers; 896 hidden; 14 attention heads). It does not accept LFM weights or masquerade as a generic single-token LM.

## CPU implementation

- Read-only mmap tensor access; no duplicate full FP32 checkpoint, LibTorch, CUDA, JVM or GPU.
- Apple Accelerate SGEMV and vDSP on iOS, portable scalar fallback elsewhere.
- Signed CST with singleton fast path, RMSNorm, causal RoPE, per-context preallocated KV, tied first-root projection, root-conditioned count/tail/morph heads.
- Precomputed slot position/length projections and shared local-head input projections. Root conditioner computed on demand (avoids another large lookup table on mobile).
- Greedy and top-k temperature sampling. Counts and whitespace use MAP. Sampling RNG is native and deterministic on reset, not promised to reproduce PyTorch's RNG.
- Independent model/context lifetime, invalid-ID and context-bound checks. Only trusted immutable model artifacts with verified SHA-256 should be opened.

See the `mercan_gulec_vmtp_*` declarations in `mercan.h`. The caller supplies exact V4 lexical and morph IDs. Decode a unit, predict its successor, realize/fallback that program, and commit the realized unit on the next decode call. Do not feed an invalid realization or a flattened ordinary LFM token stream. There is no global EOS supervision in this checkpoint. Raw-text exact Zemberek 0.21 tokenization/realization on iOS remains a separate dependency. Linux GraalVM .so libraries, CUDA Graph and FlashGraph are deliberately not ported.

## Test on iPhone

Build the ios-lfm branch and open Settings / Benchmark. Use **Test Gulec .mercan** to select the verified 291M 1B-token FP32 model file in Files. The probe temporarily releases the active chat runtime and restores its selected model afterward; chat KV is rebuilt as needed. It runs five fixed, pretokenized causal steps with root/morph reference IDs and reports units/s, not BPE tokens/s. This does not add messages or enable raw-text chat. The 1.17 GB FP32 mapping may still exceed the available app memory on some devices; no mobile quantization or actual iPhone speed is claimed.

## Verified before commit

TRUBA CPU job 7280237, real exported checkpoint, C++17 Linux scalar fallback:
5/5 greedy root/morph outputs identical to FP32 Torch reference. Maximum hidden relative L2 1.70e-6. The five sequential decode+predict steps took 1.37 s on that host. Reset, retained model ownership, seeded native sampling repeatability and invalid-ID tests passed. Initial job 7280225 found a sign-mask shape/type mismatch; fixed using the actual 512 x 896 I32 tensor. Apple Accelerate, Swift integration and the device memory/speed need Xcode and physical-device testing.

To reproduce the host test with the separately exported model and its cpu_reference.json:

    c++ -std=c++17 -O3 -fPIC -shared -Iruntime/libmercan/include architectures/gulec/vmtp_decoder.cpp -o libvmtp.so
    python3 tests/gulec_vmtp_cpu_parity.py ./libvmtp.so /path/to/export/result

On macOS use clang++ -dynamiclib -framework Accelerate instead of -shared. The checkpoint/reference files are not in GitHub.


## Opt-in raw-text research preview (Program SDK)
The program architecture is registered through the append-only Architecture SDK, and a separate custom tokenizer provider is registered as gulec_v4_native017_preview. Exact gulec_mixed_root_control_v4 remains the declared model contract; the runtime will reject implicit substitution. In Manage Models explicitly enable the experimental tokenizer, then import/select the existing model. The app uses a separate structured session, actual native root/morph prediction and realization, and commits the realized program (including lexical fallback when necessary). No LFM loader or fake single-token logits are used.

This is an opt-in research continuation mode only, not exact Zemberek 0.21. The earlier native 0.17.2 pilot had 213/300 exact mixed-ID+lexical+byte checks and 48/48 historical output traces. See the host regression for current results. It ignores web tools, instruction templates, document grounding, reasoning and sampling knobs other than temperature and top-k. The base model is not instruction-tuned. Context is capped at 1024 native positions and generation at 128 programs; report units/s, not BPE tokens/s. Existing LFM and exact pretokenized benchmark remain separate. The correct long-term solution is an exact portable 0.21 tokenizer provider and full parity gate.

## EOS-supervised decoder updates

A container declaring `gulec-vmtp.eos_supervision=first_root_compact_id_2` uses compact first-root class 2 as end of text. It returns a terminal singleton rather than running count, tail or morph classifiers. The Program SDK stops before realization or KV insertion; a subsequent call returns zero until reset/prefill. Old containers declaring `none` or omitting the field continue to exclude classes 0–2. Unknown declarations are rejected. The app's Manage Models → Güleç decoder switch enables the existing conversation-screen continuation path, independent of the benchmark. The 0.17 tokenizer remains an explicit preview, not exact Zemberek 0.21. Actual latest-checkpoint/device performance must be validated separately; this is not an instruction-tuned chat model.
