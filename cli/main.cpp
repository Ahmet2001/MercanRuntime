#include "mercan.h"
#include "mercan_arch.h"
#include "mercan_graph.h"
#include "mercan_kv.h"
#include "mercan_plugin.h"
#include "mercan_tensor.h"
#include "mercan_tokenizer.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

namespace fs = std::filesystem;

static constexpr const char * VERSION = "0.1.2";

// NedoLM/Mercan chat-control IDs. The textual aliases are <|im_start|> and
// <|im_end|>, while the training roles are Turkish: kullanici / asistan.
static constexpr mercan_token NEDOLM_MESSAGE_START_TOKEN = 32000;
static constexpr mercan_token NEDOLM_MESSAGE_END_TOKEN = 32001;

// Chat formatting is architecture-specific. NedoLM/Mercan uses Turkish ChatML
// roles and its own structural IDs; other architectures (e.g. LFM3) use the
// upstream ChatML roles, an explicit BOS and the vocabulary's EOG set.
struct chat_format {
    bool nedolm = true;
    bool parse_special = false;
    std::string bos;
    std::string user_role = "kullanici";
    std::string assistant_role = "asistan";
    std::string generation_suffix; // appended after the assistant header
    bool strip_reasoning = false;  // output starts inside <think>; keep text after </think>
    bool stop_at_think_close = false; // reasoning-off mode: a </think> ends the answer

    std::string render(const std::vector<std::pair<std::string, std::string>> & turns) const {
        std::string out = bos;
        for (const auto & t : turns) {
            out += "<|im_start|>" + t.first + "\n" + t.second + "<|im_end|>\n";
        }
        out += "<|im_start|>" + assistant_role + "\n" + generation_suffix;
        return out;
    }
};

static chat_format chat_format_for(mercan_model * model) {
    chat_format fmt;
    const char * arch = mercan_model_architecture(model);
    if (arch && std::string(arch) == "lfm3") {
        fmt.nedolm = false;
        fmt.parse_special = true;
        fmt.bos = "<|startoftext|>";
        fmt.user_role = "user";
        fmt.assistant_role = "assistant";
        // LFM3's reasoning-off form ("<think></think>") answers, emits a stray
        // </think> and repeats the answer (same on upstream llama.cpp), so the
        // reasoning block is always opened and stripped from the printed answer.
        fmt.generation_suffix = "<think>";
        fmt.strip_reasoning = true;
    }
    return fmt;
}

static void die(const std::string & message) {
    std::cerr << "mercan: " << message << "\n";
    std::exit(1);
}

static std::string cache_root() {
    if (const char * p = std::getenv("MERCAN_CACHE")) return p;
    if (const char * p = std::getenv("XDG_CACHE_HOME")) return (fs::path(p) / "mercan").string();
    if (const char * p = std::getenv("HOME")) return (fs::path(p) / ".cache" / "mercan").string();
    return ".mercan-cache";
}

static bool safe_hf_component(const std::string & s, bool allow_slash) {
    if (s.empty()) return false;
    for (unsigned char c : s) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
            (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.') continue;
        if (allow_slash && c == '/') continue;
        return false;
    }
    return true;
}

struct hf_spec {
    std::string repo;
    std::string filename = "model.mercan";
};

static hf_spec parse_hf_spec(const std::string & input) {
    hf_spec out;
    const auto colon = input.find(':');
    out.repo = colon == std::string::npos ? input : input.substr(0, colon);
    if (colon != std::string::npos) out.filename = input.substr(colon + 1);

    const auto slash = out.repo.find('/');
    if (slash == std::string::npos || slash == 0 || slash + 1 >= out.repo.size() ||
        out.repo.find('/', slash + 1) != std::string::npos) {
        die("Hugging Face model must be owner/repo or owner/repo:filename.mercan");
    }
    if (!safe_hf_component(out.repo, true) || !safe_hf_component(out.filename, false)) {
        die("invalid characters in Hugging Face model reference");
    }
    if (out.filename.size() < 7 || out.filename.substr(out.filename.size() - 7) != ".mercan") {
        die("Hugging Face artifact must end in .mercan");
    }
    return out;
}

static fs::path pull_hf(const hf_spec & spec, bool force = false) {
    fs::path dst = fs::path(cache_root()) / "huggingface" / spec.repo / spec.filename;
    if (!force && fs::exists(dst) && fs::file_size(dst) > 0) {
        std::cout << "Using cached model: " << dst << "\n";
        return dst;
    }

    fs::create_directories(dst.parent_path());
    fs::path tmp = dst;
    tmp += ".part";
    std::error_code ec;
    fs::remove(tmp, ec);

    const std::string url = "https://huggingface.co/" + spec.repo + "/resolve/main/" + spec.filename + "?download=true";
    std::cout << "Pulling " << spec.repo << "/" << spec.filename << " from Hugging Face...\n";

#ifdef _WIN32
    const std::string cmd = "curl.exe -fL --retry 3 --connect-timeout 20 -o \"" + tmp.string() + "\" \"" + url + "\"";
#else
    const std::string cmd = "curl -fL --retry 3 --connect-timeout 20 -o '" + tmp.string() + "' '" + url + "'";
#endif
    const int rc = std::system(cmd.c_str());
    if (rc != 0 || !fs::exists(tmp) || fs::file_size(tmp) == 0) {
        fs::remove(tmp, ec);
        die("download failed; make sure curl is installed and the Hugging Face repository is public");
    }
    fs::rename(tmp, dst, ec);
    if (ec) {
        fs::remove(dst, ec);
        ec.clear();
        fs::rename(tmp, dst, ec);
    }
    if (ec) die("could not move downloaded model into cache: " + ec.message());

    std::cout << "Saved: " << dst << "\n";
    return dst;
}

static fs::path resolve_model(const std::string & input) {
    fs::path p(input);
    if (fs::exists(p)) return fs::absolute(p);
    return pull_hf(parse_hf_spec(input));
}

static std::vector<mercan_token> tokenize(mercan_model * model, const std::string & text, bool parse_special) {
    int32_t n = mercan_tokenize(model, text.data(), text.size(), false, parse_special, nullptr, 0);
    if (n == 0 && !text.empty()) die(std::string("tokenization failed: ") + mercan_last_error());
    if (n < 0) n = -n;
    std::vector<mercan_token> tokens(static_cast<size_t>(std::max(1, n)));
    int32_t got = mercan_tokenize(model, text.data(), text.size(), false, parse_special, tokens.data(), static_cast<int32_t>(tokens.size()));
    if (got < 0) {
        tokens.resize(static_cast<size_t>(-got));
        got = mercan_tokenize(model, text.data(), text.size(), false, parse_special, tokens.data(), static_cast<int32_t>(tokens.size()));
    }
    if (got < 0) die("token buffer sizing failed");
    tokens.resize(static_cast<size_t>(got));
    return tokens;
}

static std::string token_piece(mercan_model * model, mercan_token token) {
    char small[64];
    int32_t n = mercan_token_to_piece(model, token, small, sizeof(small), false);
    if (n >= 0 && n <= static_cast<int32_t>(sizeof(small))) return std::string(small, small + n);
    if (n < 0) {
        std::vector<char> buf(static_cast<size_t>(-n));
        n = mercan_token_to_piece(model, token, buf.data(), static_cast<int32_t>(buf.size()), false);
        if (n >= 0) return std::string(buf.data(), buf.data() + n);
    }
    return {};
}

struct run_options {
    std::string model;
    std::string prompt;
    int max_tokens = 256;
    float temperature = 0.7f;
    int top_k = 40;
    float top_p = 0.95f;
    float min_p = 0.05f;
    float repeat_penalty = 1.10f;
    int repeat_last_n = 64;
    int threads = 0;
    bool show_thinking = false; // stream the model's <think> reasoning (reasoning models only)
    bool no_thinking = false;   // reasoning-off mode (faster, less accurate)
    std::vector<std::string> plugins;
#ifdef MERCAN_CUDA_BUILD
    int gpu_layers = -1;
#else
    int gpu_layers = 0;
#endif
};

static std::string generate(mercan_model * model, const run_options & opt, const chat_format & fmt,
                            const std::string & formatted_prompt) {
    mercan_context_params cp = mercan_context_default_params();
    if (opt.threads > 0) cp.n_threads = cp.n_threads_batch = opt.threads;
    mercan_context * ctx = mercan_context_create(model, cp);
    if (!ctx) die(std::string("context creation failed: ") + mercan_last_error());

    auto prompt_tokens = tokenize(model, formatted_prompt, fmt.parse_special);
    if (prompt_tokens.empty()) {
        mercan_context_free(ctx);
        die("prompt produced no tokens");
    }

    const int batch_size = 512;
    for (size_t i = 0; i < prompt_tokens.size();) {
        const int n = static_cast<int>(std::min<size_t>(batch_size, prompt_tokens.size() - i));
        if (mercan_decode(ctx, prompt_tokens.data() + i, n) != 0) {
            const std::string err = mercan_last_error();
            mercan_context_free(ctx);
            die("prompt decode failed: " + err);
        }
        i += static_cast<size_t>(n);
    }

    std::string text;
    const mercan_token eos = mercan_eos_token(model);
    mercan_sampler_params sampler = mercan_sampler_default_params();
    sampler.temperature = opt.temperature;
    sampler.top_k = opt.top_k;
    sampler.top_p = opt.top_p;
    sampler.min_p = opt.min_p;
    sampler.repeat_penalty = opt.repeat_penalty;
    sampler.repeat_last_n = opt.repeat_last_n;

    // --show-thinking: stream the reasoning (dimmed on a terminal) and then the
    // answer as they are generated. The returned value is still the answer only.
    const bool stream = opt.show_thinking && fmt.strip_reasoning;
#ifdef _WIN32
    const bool tty = false;
#else
    const bool tty = isatty(STDOUT_FILENO) != 0;
#endif
    const char * dim_on = tty ? "\033[2m" : "";
    const char * dim_off = tty ? "\033[0m" : "";
    static const std::string think_close = "</think>";
    size_t shown = 0;
    bool reasoning_closed = false;
    bool answer_started = false;
    auto stream_out = [&](bool final_flush) {
        if (!reasoning_closed) {
            const auto close = text.find(think_close, shown);
            if (close != std::string::npos) {
                std::cout << text.substr(shown, close - shown) << dim_off << "\n\n";
                shown = close + think_close.size();
                reasoning_closed = true;
            } else {
                // hold back a possible partial "</think>" until the next piece
                const size_t hold = final_flush ? 0 : think_close.size() - 1;
                if (text.size() > shown + hold) {
                    std::cout << text.substr(shown, text.size() - hold - shown);
                    shown = text.size() - hold;
                }
                std::cout << std::flush;
                return;
            }
        }
        if (!answer_started) {
            const auto first = text.find_first_not_of(" \t\r\n", shown);
            if (first == std::string::npos) { shown = text.size(); std::cout << std::flush; return; }
            shown = first;
            answer_started = true;
        }
        std::cout << text.substr(shown) << std::flush;
        shown = text.size();
    };
    if (stream) std::cout << dim_on << std::flush;

    for (int i = 0; i < opt.max_tokens; ++i) {
        mercan_token next = mercan_sample_next(ctx, sampler);
        if (next < 0) {
            const std::string err = mercan_last_error();
            mercan_context_free(ctx);
            die("sampling failed: " + err);
        }

        // Stop structural chat tokens before they are converted to text or fed
        // back into the decoder. This prevents <|im_end|>/<|im_start|> leakage.
        if (fmt.nedolm) {
            if (next == eos ||
                next == NEDOLM_MESSAGE_END_TOKEN ||
                next == NEDOLM_MESSAGE_START_TOKEN) {
                break;
            }
        } else if (next == eos || mercan_token_is_eog(model, next)) {
            break;
        }

        const std::string piece = token_piece(model, next);
        text += piece;

        // Reasoning-off LFM3 tends to answer, emit a stray </think> and then
        // repeat the answer; the text before </think> is the answer.
        if (fmt.stop_at_think_close) {
            const auto close = text.find("</think>");
            if (close != std::string::npos) {
                text.resize(close);
                break;
            }
        }
        if (stream) stream_out(false);

        // Compatibility fallback for artifacts/tokenizers that surface a
        // textual alias as ordinary pieces instead of the structural ID.
        const auto end_stop = text.find("<|im_end|>");
        const auto start_stop = text.find("<|im_start|>");
        const auto stop = std::min(end_stop, start_stop);
        if (stop != std::string::npos) {
            text.resize(stop);
            break;
        }

        if (mercan_decode(ctx, &next, 1) != 0) break;
    }

    mercan_context_free(ctx);

    if (stream) {
        stream_out(true);
        if (!reasoning_closed) std::cout << dim_off;
        std::cout << std::flush;
    }

    if (fmt.strip_reasoning) {
        const auto close = text.find("</think>");
        if (close == std::string::npos) {
            std::cerr << "mercan: reasoning did not finish within " << opt.max_tokens
                      << " tokens; raise --max-tokens\n";
            return {};
        }
        text.erase(0, close + std::strlen("</think>"));
        const auto first = text.find_first_not_of(" \t\r\n");
        text.erase(0, first == std::string::npos ? text.size() : first);
    }
    return text;
}

static void print_help() {
    std::cout
        << "Mercan CLI " << VERSION << "\n\n"
        << "Usage:\n"
        << "  mercan run <model.mercan|owner/repo[:file.mercan]> [options]\n"
        << "  mercan pull <owner/repo[:file.mercan]>\n"
        << "  mercan gulec MODEL.gulec UNITS.txt\n"
        << "  mercan arch list\n"
        << "  mercan tokenizer list\n"
        << "  mercan graph abi\n"
        << "  mercan tensor abi\n"
        << "  mercan kv abi\n"
        << "  mercan plugin list\n"
        << "  mercan plugin load <library>\n"
        << "  mercan --version\n\n"
        << "Run options:\n"
        << "  -p, --prompt TEXT       single-shot prompt (otherwise interactive)\n"
        << "  -n, --max-tokens N      maximum generated tokens (default 256)\n"
        << "  --temperature F         sampling temperature (default 0.7; 0 = greedy)\n"
        << "  --top-k N               top-k sampling (default 40)\n"
        << "  --top-p F               nucleus cutoff (default 0.95)\n"
        << "  --min-p F               minimum probability ratio (default 0.05)\n"
        << "  --repeat-penalty F      repetition penalty (default 1.10)\n"
        << "  --repeat-last-n N       repetition window (default 64)\n"
        << "  -t, --threads N         CPU threads\n"
        << "  --show-thinking         stream the model's <think> reasoning (reasoning models, e.g. LFM3)\n"
        << "  --no-thinking           answer without reasoning (faster, less accurate; LFM3)\n"
        << "  --plugin PATH           load external architecture/tokenizer plugin\n"
        << "  --gpu-layers N          GPU layers (-1 = all; CUDA build defaults to -1)\n\n"
        << "Examples:\n"
        << "  mercan run model.mercan\n"
        << "  mercan run Ahmet2001/Mercan-0.8B-SFT\n"
        << "  mercan run Ahmet2001/Mercan-0.8B-SFT:model-q4.mercan -p \"Merhaba\"\n";
}

static void load_plugin_or_die(const std::string & path) {
    const int rc = mercan_plugin_load_v1(path.c_str());
    if (rc < 0) die(std::string("plugin load failed: ") + mercan_plugin_last_error_v1());
}

static void load_plugins_from_env() {
    const char * raw = std::getenv("MERCAN_PLUGINS");
    if (!raw || !*raw) return;
    const char separator =
#ifdef _WIN32
        ';';
#else
        ':';
#endif
    std::stringstream ss(raw);
    std::string item;
    while (std::getline(ss, item, separator)) {
        if (!item.empty()) load_plugin_or_die(item);
    }
}

static int command_run(int argc, char ** argv) {
    if (argc < 3) die("missing model; try 'mercan run --help'");
    run_options opt;
    opt.model = argv[2];
    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char * flag) -> std::string {
            if (++i >= argc) die(std::string("missing value for ") + flag);
            return argv[i];
        };
        if (a == "-p" || a == "--prompt") opt.prompt = need(a.c_str());
        else if (a == "-n" || a == "--max-tokens") opt.max_tokens = std::stoi(need(a.c_str()));
        else if (a == "--temperature") opt.temperature = std::stof(need(a.c_str()));
        else if (a == "--top-k") opt.top_k = std::stoi(need(a.c_str()));
        else if (a == "--top-p") opt.top_p = std::stof(need(a.c_str()));
        else if (a == "--min-p") opt.min_p = std::stof(need(a.c_str()));
        else if (a == "--repeat-penalty") opt.repeat_penalty = std::stof(need(a.c_str()));
        else if (a == "--repeat-last-n") opt.repeat_last_n = std::stoi(need(a.c_str()));
        else if (a == "-t" || a == "--threads") opt.threads = std::stoi(need(a.c_str()));
        else if (a == "--show-thinking") opt.show_thinking = true;
        else if (a == "--no-thinking") opt.no_thinking = true;
        else if (a == "--plugin") opt.plugins.push_back(need(a.c_str()));
        else if (a == "--gpu-layers") opt.gpu_layers = std::stoi(need(a.c_str()));
        else if (a == "-h" || a == "--help") { print_help(); return 0; }
        else die("unknown option: " + a);
    }

    for (const auto & plugin : opt.plugins) load_plugin_or_die(plugin);
    fs::path model_path = resolve_model(opt.model);
    mercan_backend_init();
    mercan_model_params mp = mercan_model_default_params();
    mp.n_gpu_layers = opt.gpu_layers;
#ifdef MERCAN_CUDA_BUILD
    std::cout << "Backend: CUDA";
    if (opt.gpu_layers < 0) std::cout << " (all layers)";
    else std::cout << " (" << opt.gpu_layers << " GPU layers)";
    std::cout << "\n";
#else
    std::cout << "Backend: CPU";
    if (opt.gpu_layers != 0) std::cout << " (CUDA backend not included in this build)";
    std::cout << "\n";
#endif
    std::cout << "Loading " << model_path << "...\n";
    mercan_model * model = mercan_model_load(model_path.string().c_str(), mp);
    if (!model) die(std::string("model load failed: ") + mercan_last_error());

    chat_format fmt = chat_format_for(model);
    if (opt.no_thinking && fmt.strip_reasoning) {
        fmt.generation_suffix = "<think></think>";
        fmt.strip_reasoning = false;
        fmt.stop_at_think_close = true;
    }
    std::vector<std::pair<std::string, std::string>> turns;
    const bool streamed = opt.show_thinking && fmt.strip_reasoning; // generate() already printed it
    if (!opt.prompt.empty()) {
        turns.emplace_back(fmt.user_role, opt.prompt);
        const std::string answer = generate(model, opt, fmt, fmt.render(turns));
        std::cout << (streamed ? "" : answer) << "\n";
    } else {
        std::cout << "Mercan ready. Type /exit to quit.\n\n";
        std::string line;
        while (true) {
            std::cout << "> " << std::flush;
            if (!std::getline(std::cin, line)) break;
            if (line == "/exit" || line == "/quit") break;
            if (line.empty()) continue;
            turns.emplace_back(fmt.user_role, line);
            const std::string answer = generate(model, opt, fmt, fmt.render(turns));
            std::cout << (streamed ? "" : answer) << "\n\n";
            turns.emplace_back(fmt.assistant_role, answer);
        }
    }

    mercan_model_free(model);
    mercan_backend_free();
    return 0;
}

static int command_arch(int argc, char ** argv) {
    if (argc != 3 || std::string(argv[2]) != "list") {
        die("usage: mercan arch list");
    }
    const size_t count = mercan_arch_count_v1();
    std::cout << "Mercan Architecture SDK ABI " << MERCAN_ARCH_ABI_VERSION << "\n";
    for (size_t i = 0; i < count; ++i) {
        const mercan_architecture_v1 * arch = mercan_arch_at_v1(i);
        if (!arch) continue;
        std::cout << arch->name;
        if (arch->display_name && *arch->display_name) std::cout << "\t" << arch->display_name;
        if (arch->default_tokenizer && *arch->default_tokenizer) std::cout << "\ttokenizer=" << arch->default_tokenizer;
        if (arch->flags & MERCAN_ARCH_GRAPH_ABI_V1_PRIMITIVES) std::cout << "\tgraph-abi-v1";
        if (arch->flags & MERCAN_ARCH_TENSOR_ABI_V1) std::cout << "\ttensor-abi-v1";
        if (arch->flags & MERCAN_ARCH_KV_ABI_V1) std::cout << "\tkv-abi-v1";
        if (arch->flags & MERCAN_ARCH_GRAPH_CALLBACK_V1) std::cout << "\tgraph-callback-v1";
        if (arch->flags & MERCAN_ARCH_BUILTIN) std::cout << "\tbuiltin";
        std::cout << "\n";
    }
    return 0;
}

static int command_graph(int argc, char ** argv) {
    if (argc != 3 || std::string(argv[2]) != "abi") {
        die("usage: mercan graph abi");
    }
    std::cout << "Mercan Graph ABI " << MERCAN_GRAPH_ABI_VERSION << "\n"
              << "tensor_handles=opaque\n"
              << "primitives=get_rows,cast_f32,swiglu_split,view_2d,mul,add,concat,matmul,rms_norm,rope_ext,self_attention\n"
              << "attention=runtime-owned-mask-and-cache\n"
              << "outputs=set_output,finalize\n"
              << "tensor_resolver=tensor-abi-v1\n";
    return 0;
}

static int command_plugin(int argc, char ** argv) {
    if (argc < 3) die("usage: mercan plugin <list|load PATH>");
    const std::string action = argv[2];
    if (action == "load") {
        if (argc != 4) die("usage: mercan plugin load <library>");
        load_plugin_or_die(argv[3]);
    } else if (action != "list") {
        die("usage: mercan plugin <list|load PATH>");
    }
    std::cout << "Mercan Plugin ABI " << MERCAN_PLUGIN_ABI_VERSION << "\n";
    for (size_t i = 0; i < mercan_plugin_count_v1(); ++i) {
        const char * name = mercan_plugin_name_v1(i);
        const char * version = mercan_plugin_version_v1(i);
        const char * path = mercan_plugin_path_v1(i);
        std::cout << (name ? name : "<unnamed>");
        if (version && *version) std::cout << "\tversion=" << version;
        if (path && *path) std::cout << "\t" << path;
        std::cout << "\n";
    }
    return 0;
}

static int command_kv(int argc, char ** argv) {
    if (argc != 3 || std::string(argv[2]) != "abi") {
        die("usage: mercan kv abi");
    }
    std::cout << "Mercan KV Cache ABI " << MERCAN_KV_ABI_VERSION << "\n"
              << "handles=opaque\n"
              << "views=base,sliding-window\n"
              << "batch_tensors=k_indices,v_indices,attention_mask\n"
              << "mutation=runtime-owned\n";
    return 0;
}

static int command_tensor(int argc, char ** argv) {
    if (argc != 3 || std::string(argv[2]) != "abi") {
        die("usage: mercan tensor abi");
    }
    std::cout << "Mercan Tensor ABI " << MERCAN_TENSOR_ABI_VERSION << "\n"
              << "handles=opaque\n"
              << "lookup=tensor_by_name,require_tensor\n"
              << "declarations=required,optional,weight,state\n";
    return 0;
}

static int command_tokenizer(int argc, char ** argv) {
    if (argc != 3 || std::string(argv[2]) != "list") {
        die("usage: mercan tokenizer list");
    }
    const size_t count = mercan_tokenizer_count_v1();
    std::cout << "Mercan Tokenizer SDK ABI " << MERCAN_TOKENIZER_ABI_VERSION << "\n";
    for (size_t i = 0; i < count; ++i) {
        const mercan_tokenizer_v1 * tok = mercan_tokenizer_at_v1(i);
        if (!tok) continue;
        std::cout << tok->name;
        if (tok->display_name && *tok->display_name) std::cout << "\t" << tok->display_name;
        if (tok->flags & MERCAN_TOKENIZER_BACKEND_MANAGED) std::cout << "\tbackend-managed";
        if (tok->flags & MERCAN_TOKENIZER_BUILTIN) std::cout << "\tbuiltin";
        std::cout << "\n";
    }
    return 0;
}


static int command_gulec(int argc, char ** argv) {
    if (argc != 4) die("usage: mercan gulec MODEL.gulec UNITS.txt");
    std::ifstream f(argv[3]);
    if (!f) die("cannot open Gulec units file");
    std::vector<int32_t> roots, morphs;
    std::vector<uint32_t> ro{0}, mo{0};
    std::string line;
    auto read_ids = [](const std::string & part, std::vector<int32_t> & ids, int max_id) {
        std::istringstream input(part);
        std::string word;
        while (input >> word) {
            size_t end=0;
            long long value;
            try { value=std::stoll(word,&end); }
            catch (...) { die("invalid Gulec ID: "+word); return; }
            if (end!=word.size() || value<0 || value>max_id) die("Gulec ID outside vocabulary: "+word);
            ids.push_back(static_cast<int32_t>(value));
        }
    };
    while (std::getline(f,line)) {
        auto sep=line.find('|');
        if (sep==std::string::npos || line.find('|',sep+1)!=std::string::npos)
            die("each Gulec unit must be 'root IDs | morph IDs'");
        if (ro.size()>MERCAN_GULEC_MAX_UNITS) die("too many Gulec units");
        read_ids(line.substr(0,sep),roots,31999);
        read_ids(line.substr(sep+1),morphs,336);
        if (roots.size()-ro.back()<1 || roots.size()-ro.back()>64 || morphs.size()>UINT32_MAX)
            die("invalid Gulec unit length");
        ro.push_back(static_cast<uint32_t>(roots.size()));
        mo.push_back(static_cast<uint32_t>(morphs.size()));
    }
    if (f.bad() || ro.size()==1) die("empty or unreadable Gulec units file");
    auto * model=mercan_gulec_load(argv[2]);
    if (!model) die(mercan_gulec_last_error());
    uint32_t n=static_cast<uint32_t>(ro.size()-1);
    std::vector<float> output(size_t(n)*MERCAN_GULEC_DIM);
    int status=mercan_gulec_encode(model,roots.data(),roots.size(),ro.data(),
        morphs.data(),morphs.size(),mo.data(),n,output.data(),output.size());
    mercan_gulec_free(model);
    if (status) die(mercan_gulec_last_error());
    std::cout.precision(std::numeric_limits<float>::max_digits10);
    std::cout << "[";
    for(uint32_t i=0;i<n;++i) {
        if(i) std::cout << ",";
        std::cout << "[";
        for(uint32_t j=0;j<MERCAN_GULEC_DIM;++j) {
            if(j) std::cout << ",";
            std::cout << output[size_t(i)*MERCAN_GULEC_DIM+j];
        }
        std::cout << "]";
    }
    std::cout << "]\n";
    return 0;
}

int main(int argc, char ** argv) {
    if (argc < 2) { print_help(); return 0; }
    const std::string cmd = argv[1];
    load_plugins_from_env(); // MERCAN_PLUGINS
    if (cmd == "--version" || cmd == "version") {
        std::cout << "mercan " << VERSION << " (libmercan " << mercan_version()
#ifdef MERCAN_CUDA_BUILD
                  << ", backend cuda)\n";
#else
                  << ", backend cpu)\n";
#endif
        return 0;
    }
    if (cmd == "-h" || cmd == "--help" || cmd == "help") { print_help(); return 0; }
    if (cmd == "gulec") return command_gulec(argc, argv);
    if (cmd == "arch") return command_arch(argc, argv);
    if (cmd == "tokenizer") return command_tokenizer(argc, argv);
    if (cmd == "graph") return command_graph(argc, argv);
    if (cmd == "tensor") return command_tensor(argc, argv);
    if (cmd == "kv") return command_kv(argc, argv);
    if (cmd == "plugin") return command_plugin(argc, argv);
    if (cmd == "pull") {
        if (argc < 3) die("missing Hugging Face repository");
        const auto p = pull_hf(parse_hf_spec(argv[2]), argc > 3 && std::string(argv[3]) == "--force");
        std::cout << p << "\n";
        return 0;
    }
    if (cmd == "run") return command_run(argc, argv);
    die("unknown command: " + cmd);
    return 1;
}
