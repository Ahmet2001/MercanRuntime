<p align="center">
  <a href="https://mercan.ethosoft.org">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand-dark.svg">
      <img src="docs/assets/brand-light.svg" alt="Mercan · Ethosoft" height="56">
    </picture>
  </a>
</p>

<p align="center">
  <img src="docs/assets/mercan-hero.svg" alt="Mercan — a rotating 3D coral made of particles" width="880">
</p>

<h1 align="center">Mercan Runtime</h1>

<p align="center">
  <b>Native local inference for Mercan / NedoLM models.</b><br>
  One self-contained <code>.mercan</code> file, one command: <code>mercan run</code>.
</p>

<p align="center">
  <a href="https://github.com/Ahmet2001/MercanRuntime/actions/workflows/mercan-linux.yml"><img src="https://github.com/Ahmet2001/MercanRuntime/actions/workflows/mercan-linux.yml/badge.svg?branch=main" alt="Linux CLI build"></a>
  <a href="https://github.com/Ahmet2001/MercanRuntime/actions/workflows/nedo-tokenizer-ffi.yml"><img src="https://github.com/Ahmet2001/MercanRuntime/actions/workflows/nedo-tokenizer-ffi.yml/badge.svg?branch=main" alt="NedoTokenizer ABI"></a>
  <a href="https://github.com/Ahmet2001/MercanRuntime/releases/latest"><img src="https://img.shields.io/github/v/release/Ahmet2001/MercanRuntime?label=release&color=AF372E" alt="Latest release"></a>
  <a href="https://huggingface.co/MercanAI/Mercan-0.8B-SFT"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Mercan--0.8B--SFT-FFD21E" alt="Hugging Face model"></a>
</p>
<p align="center">
  <img src="https://img.shields.io/badge/platform-Linux%20x86__64-1E1716?logo=linux&logoColor=white" alt="Linux x86_64">
  <img src="https://img.shields.io/badge/CUDA-auto--detected-76B900?logo=nvidia&logoColor=white" alt="CUDA">
  <img src="https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white" alt="C++17">
  <img src="https://img.shields.io/badge/Rust-tokenizer-B7410E?logo=rust&logoColor=white" alt="Rust">
  <img src="https://img.shields.io/badge/backend-llama.cpp%20%2F%20ggml-555" alt="llama.cpp / ggml">
  <img src="https://img.shields.io/badge/language-T%C3%BCrk%C3%A7e-D24E40" alt="Turkish">
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#usage">Usage</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#sdk-and-plugins">SDK &amp; plugins</a> ·
  <a href="#build-from-source">Build</a> ·
  <a href="https://mercan.ethosoft.org">Website</a>
</p>

---

## Features

- **One-command inference.** `mercan run` takes a local `.mercan` file or a Hugging Face repo, downloads it once and caches it.
- **Self-contained model format.** `.mercan` v1 builds on GGUF v3 and embeds the tokenizer assets, identity metadata and a compatibility contract. It contains no executable code.
- **Exact tokenizer.** The original NDSRF004 Rust NedoTokenizer runs through an FFI bridge. Encode/decode is byte-exact and verified by vocabulary SHA-256.
- **CPU or CUDA, chosen for you.** The installer picks the CUDA build when a working NVIDIA driver is present.
- **Turkish chat out of the box.** Chat roles default to `sistem` / `kullanici` / `asistan`, a built-in system prompt is included, and output streams as it is generated.
- **Optional web search.** The CLI queries a self-hosted SearXNG instance, fetches the result pages and hands their text to the model. No API key is needed.
- **Extensible.** A versioned Architecture / Tokenizer SDK, Tensor / Graph / KV ABIs and a dynamic plugin loader let new model families run without patching llama.cpp.

## Quick start

```bash
curl -fsSL https://raw.githubusercontent.com/Ahmet2001/MercanRuntime/main/install.sh | sh
mercan run MercanAI/Mercan-0.8B-SFT
```

## Installation

### Windows x86_64 (native CPU preview)

The Windows CLI package is produced by the [Windows workflow](https://github.com/Ahmet2001/MercanRuntime/actions/workflows/mercan-windows.yml). No WSL, Python or Java is needed for local inference. Extract the ZIP, then in PowerShell:

```powershell
.\bin\mercan.exe --version
# Authenticate using HF_TOKEN or a cached hf auth login for a private model.
.\bin\mercan.exe run MercanAI/Gulec-291M-1B-Base --gulec-preview --device cpu -p "Türkiye'nin başkenti" -n 32
```

Güleç uses Win32 read-only memory mapping and the same FP32 CPU program backend. The native 0.17 tokenizer remains an explicit research preview; exact 0.21 parity and vMTP GPU offload are not supported. Windows build/test artifacts are not a published release until explicitly released.

### Linux x86_64 (prebuilt)

```bash
curl -fsSL https://raw.githubusercontent.com/Ahmet2001/MercanRuntime/main/install.sh | sh
mercan --version
```

The installer downloads the matching archive from the [latest release](https://github.com/Ahmet2001/MercanRuntime/releases/latest). It is configured through environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `MERCAN_PREFIX` | `/usr/local` | Install prefix. Use `$HOME/.local` to install without root. |
| `MERCAN_FORCE_CPU` | `0` | Set to `1` to install the CPU build even on NVIDIA systems. |
| `MERCAN_VERSION` | `latest` | Pin a release tag, e.g. `v0.1.2`. |
| `MERCAN_GITHUB_REPO` | upstream repo | Install from a fork. |

To install without root:

```bash
MERCAN_PREFIX="$HOME/.local" sh install.sh
export PATH="$HOME/.local/bin:$PATH"
```

Each release ships `mercan-linux-x86_64-cpu.tar.gz` and `mercan-linux-x86_64-cuda.tar.gz`, each with a `.sha256` checksum.

## Usage

```text
mercan run <model.mercan | owner/repo[:file.mercan]> [options]
mercan pull <owner/repo[:file.mercan]>
mercan arch list            mercan tokenizer list
mercan graph abi            mercan tensor abi            mercan kv abi
mercan plugin list          mercan plugin load <library>
mercan --version
```

```bash
mercan run ./model.mercan                                  # interactive chat
mercan run MercanAI/Mercan-0.8B-SFT -p "Merhaba"           # single prompt
mercan run model.mercan -s "Sen yardımsever bir asistansın." -p "Merhaba"
mercan run model.mercan --web-search -p "Bugün hava durumu nasıl?"
```

<details>
<summary><b>All run options</b></summary>

| Option | Default | Description |
|---|---|---|
| `-p, --prompt TEXT` | interactive | Single-shot prompt. |
| `-s, --system TEXT` | built-in | System prompt. Pass `""` to disable it. |
| `--role-system / --role-user / --role-assistant NAME` | `sistem` / `kullanici` / `asistan` | Chat role headers. |
| `-n, --max-tokens N` | `256` | Maximum generated tokens. |
| `--temperature F` | `0.7` | Sampling temperature; `0` is greedy. |
| `--top-k N` | `40` | Top-k sampling. |
| `--top-p F` | `0.9` | Nucleus cutoff. |
| `--repeat-penalty F` | `1.15` | Penalty for recently used tokens; `1.0` disables it. |
| `--repeat-last-n N` | `64` | Window the penalty looks at; `0` disables it. |
| `-t, --threads N` | auto | CPU threads. |
| `--device auto\|cpu\|cuda` | `auto` | Use usable CUDA or CPU; explicit CUDA must succeed. |
| `--gpu-layers N` | `-1` with usable CUDA, else `0` | Layers to offload; `-1` offloads all, `0` forces CPU with auto. |
| `--plugin PATH` | — | Load an external architecture/tokenizer plugin. |
| `--web-search` | off | Search the web before every prompt (see below). |
| `--web-search-url URL` | `http://localhost:8080` | SearXNG base URL. |
| `--web-results N` | `3` | Pages fetched per search. |
| `--web-chars N` | `1500` | Characters read from each page. |

</details>

**Model cache.** Hugging Face models are stored in `$MERCAN_CACHE`, then `$XDG_CACHE_HOME/mercan`, then `~/.cache/mercan`. When only `owner/repo` is given, the CLI looks for `model.mercan`.

**Web search.** The model has no tool calling, so the CLI performs the search, fetches the pages and adds their text to the prompt. This requires a [SearXNG](https://github.com/searxng/searxng) instance, for example:

```bash
docker run -d -p 8080:8080 searxng/searxng
```

## Models

| Model | Size | Language | Format | License |
|---|---|---|---|---|
| [MercanAI/Mercan-0.8B-SFT](https://huggingface.co/MercanAI/Mercan-0.8B-SFT) | 0.8B | Turkish | `.mercan` (Q4_K_M) | Apache-2.0 |

## How it works

```mermaid
flowchart LR
    A[PyTorch / HF checkpoint] -->|mercan_convert.py| B[model.mercan]
    B --> C[mercan CLI]
    C --> D[libmercan C ABI]
    D --> E[Architecture + tokenizer registry]
    E --> F[patched llama.cpp / ggml]
    E --> G[NDSRF004 tokenizer · Rust FFI]
```

`libmercan` reads `general.architecture` before the backend loads. It resolves a registered `mercan_architecture_v1` and validates the model against it, then resolves a `mercan_tokenizer_v1`. NedoLM and NDSRF004 are the first built-in providers; dispatch has no special cases for them.

The full contract is in [`spec/MERCAN_FORMAT_V1.md`](spec/MERCAN_FORMAT_V1.md).

## SDK and plugins

### Embedding the inference runtime

Applications can load `libmercan` in-process through the public C API in
`runtime/libmercan/include/mercan.h`. Build with `MERCAN_BUILD_SHARED=ON`
to produce a shared library; the regular Linux CLI package remains static.
The Python integration lives in `ethosoftlib.mercan` in EthosoftLib.

New shared builds expose `mercan_abi_version()`, `mercan_model_params_size()`
and `mercan_context_params_size()`. Bindings should verify ABI 1 and parameter
sizes before calling functions that pass or return structs by value. ABI 1
parameter layouts are frozen; incompatible additions require new entry points.
Keep model/context handles alive for their dependents, and free all models
and contexts before freeing the process-wide backend. Concurrent use of one
context must be serialized by its owner. The CLI and EthosoftLib use the
same native generation/chat engine, including sampling, stop handling and
cooperative cancellation. See [Generation API v1](docs/GENERATION_API_V1.md).

MercanRuntime 0.3.0 and EthosoftLib 0.7.0 add verified CPU/CUDA selection,
compiled-backend and usable-device discovery, and actual model weight
placement queries. `mercan devices` prints a capability snapshot; explicit
GPU requests fail instead of silently using CPU. See
[Device API v1](docs/DEVICE_API_V1.md).

MercanRuntime 0.4.0 adds persistent native sessions. The interactive CLI and
EthosoftLib 0.8.0 retain a chat context and reuse its verified token prefix across
turns. Separate sessions share model weights and own independent KV caches.
Reset, cancellation and explicit successful-turn commits are covered by
[Session API v1](docs/SESSION_API_V1.md).

The embedding API returns pooled final-layer vectors (mean or last token) from
an owned context next to sessions on the same weights. EthosoftLib exposes it
as `Model.embed()` for local retrieval. Measured quality and intended use are in
[Embedding API v1](docs/EMBEDDING_API_V1.md).


| Surface | Header | What it provides | Docs |
|---|---|---|---|
| Architecture / Tokenizer SDK v1 | `mercan_arch.h`, `mercan_tokenizer.h` | Versioned, append-only descriptors for new model families | [ARCHITECTURE_SDK.md](docs/ARCHITECTURE_SDK.md) |
| Tensor ABI v1 | `mercan_tensor.h` | Named weight declarations and opaque `tensor_by_name` / `require_tensor` lookup | [TENSOR_ABI_V1.md](docs/TENSOR_ABI_V1.md) |
| Graph ABI v1 *(experimental)* | `mercan_graph.h` | Backend-independent ops: matmul, RMSNorm, RoPE, SwiGLU, views, concat, `self_attention`, outputs | [GRAPH_ABI_V1.md](docs/GRAPH_ABI_V1.md) |
| KV Cache ABI v1 | `mercan_kv.h` | Opaque views of the runtime-owned base and sliding-window caches | [ARCHITECTURE_SDK.md](docs/ARCHITECTURE_SDK.md) |
| Plugin ABI v1 | `mercan_plugin.h` | Load `.so` / `.dll` providers via `--plugin` or `MERCAN_PLUGINS` | [ARCHITECTURE_SDK.md](docs/ARCHITECTURE_SDK.md#dynamic-plugin-loading) |

```bash
mercan plugin load ./libmercan_arch_anka.so
MERCAN_PLUGINS=./libmercan_arch_anka.so mercan arch list
mercan run model.mercan --plugin ./libmercan_arch_anka.so
```

[`examples/plugins/anka`](examples/plugins/anka) is a separately built transformer plugin. It runs prefill and cached decode on CPU and CUDA through the generic backend, without any Anka class inside llama.cpp. For a minimal starting template, see [`examples/custom_arch`](examples/custom_arch).

### Standalone NedoTokenizer

The NDSRF004 tokenizer also ships as a model-free C library. It provides encode, byte-exact decode, vocabulary size and vocabulary SHA-256, and needs no Mercan runtime or LLM. The API is declared in [`runtime/nedo004-ffi/include/nedo004.h`](runtime/nedo004-ffi/include/nedo004.h).

```bash
cargo build --release --manifest-path runtime/nedo004-ffi/Cargo.toml
```

## Güleç vMTP (experimental native backend)

The root-conditioned Güleç model also has a native structured CPU backend for the FP32 `.mercan` research checkpoint.

```bash
# Private HF repository: authenticate locally (hf auth login or HF_TOKEN).
mercan run MercanAI/Gulec-291M-1B-Base --gulec-preview -p "Türkiye'nin başkenti" -n 32
mercan run ./model.mercan --gulec-preview --device cpu
```

The experimental native 0.17 morphology provider is opt-in, **not** exact Zemberek 0.21 (213/300 exact mixed-ID checks, 300/300 byte round-trips). Without opt-in the runtime requires the checkpoint's exact declared tokenizer. This is raw base-model continuation: CPU only, each interactive line is independent; `-n` counts program units, not BPE tokens. Temperature, top-k and seed are supported, not chat templates, web search, top-p, repeat penalty or GPU offload. See [Program SDK](docs/PROGRAM_SDK_V1.md). Existing NedoLM/CUDA session paths are unchanged.

The original standalone C++/LibTorch engine has multi-slot decoding, signed CST and a RoPE KV cache. See [`architectures/gulec/README.md`](architectures/gulec/README.md) for checkpoint export, build, exact morphology service and CLI usage. The current experimental TorchScript model format runs through `mercan-gulec`, independently from the standard `.mercan` / `mercan run` ABI.

The experimental [Güleç encoder benchmark](architectures/gulec/encoder/README.md) adds the paired BPE/Güleç native CUDA encoder path and verified H200 results. It is a standalone research runner, not yet part of the embedding API.

## Build from source

You need CMake ≥ 3.16, a C++17 compiler, Rust/Cargo, Git and curl.

```bash
git clone https://github.com/Ahmet2001/MercanRuntime.git
cd MercanRuntime
./scripts/build_linux.sh
./dist/mercan-linux-x86_64/bin/mercan --version

# CUDA build (requires the CUDA toolkit)
MERCAN_CUDA=1 MERCAN_DIST_NAME=mercan-linux-x86_64-cuda ./scripts/build_linux.sh
```

The build script:

1. checks out the pinned llama.cpp commit;
2. builds the NDSRF004 Rust bridge;
3. applies `runtime/nedolm/nedolm-llama.patch`;
4. builds `libmercan` and the `mercan` CLI with the backend linked statically.

To build and run the SDK regression tests, add `-DMERCAN_BUILD_SDK_TESTS=ON`.

For iOS builds, see [README-NEDOLM-IOS.md](README-NEDOLM-IOS.md).

## Export and publish a model

```bash
# F16 intermediate + Q4_K_M deployment artifact named model.mercan
./scripts/export_model.sh /path/to/checkpoint.pt /path/to/output

# Publish to Hugging Face (needs a valid huggingface_hub login)
python -m pip install -U huggingface_hub
python scripts/upload_hf.py /path/to/model.mercan --repo MercanAI/Mercan-0.8B-SFT
```

## Repository layout

```text
cli/                     user-facing mercan CLI
runtime/libmercan/       native C ABI and public SDK headers
core/                    architecture/tokenizer registries, plugin loader, generic backend
architectures/nedolm/    built-in NedoLM / NDSRF004 providers
runtime/nedolm/          NedoLM graph and llama.cpp patch
runtime/nedo004-ffi/     exact tokenizer bridge and standalone C SDK
runtime/NedoTokenizer/   tokenizer implementation and assets
examples/                custom_arch template and the anka plugin
scripts/                 build, convert, export and publish tools
spec/  docs/             format contract and ABI documentation
tests/                   ABI compile checks and plugin/backend regressions
```

## Status

v0.1.x includes:

- the portable model format and converter;
- the exact tokenizer bridge;
- the native runtime ABI and SDK registries;
- dynamic plugin loading;
- the local / Hugging Face CLI workflow;
- Linux packaging.

Graph ABI v1 is still experimental. Operations it does not cover yet require compiled backend support. An HTTP server / API layer is planned for a later release.

---

<p align="center">
  Built by <a href="https://ethosoft.org">Ethosoft</a> · <a href="https://mercan.ethosoft.org">mercan.ethosoft.org</a>
</p>
