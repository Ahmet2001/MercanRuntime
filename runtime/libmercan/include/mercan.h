#ifndef MERCAN_H
#define MERCAN_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#  ifdef MERCAN_BUILD_SHARED
#    define MERCAN_API __declspec(dllexport)
#  elif defined(MERCAN_USE_SHARED)
#    define MERCAN_API __declspec(dllimport)
#  else
#    define MERCAN_API
#  endif
#else
#  define MERCAN_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef int32_t mercan_token;

typedef struct mercan_model mercan_model;
typedef struct mercan_context mercan_context;

typedef struct mercan_model_params {
    int32_t n_gpu_layers;
    bool use_mmap;
    bool check_tensors;
} mercan_model_params;

typedef struct mercan_context_params {
    uint32_t n_ctx;
    uint32_t n_batch;
    int32_t n_threads;
    int32_t n_threads_batch;
} mercan_context_params;

#define MERCAN_DEFAULT_SEED UINT32_MAX

typedef struct mercan_sampler_params {
    float temperature;
    int32_t top_k;
    float top_p;
    float min_p;
    float repeat_penalty;
    int32_t repeat_last_n;
    uint32_t seed;
} mercan_sampler_params;

MERCAN_API const char * mercan_version(void);
MERCAN_API const char * mercan_last_error(void);

MERCAN_API void mercan_backend_init(void);
MERCAN_API void mercan_backend_free(void);

MERCAN_API mercan_model_params mercan_model_default_params(void);
MERCAN_API mercan_context_params mercan_context_default_params(void);
MERCAN_API mercan_sampler_params mercan_sampler_default_params(void);

MERCAN_API mercan_model * mercan_model_load(const char * path, mercan_model_params params);
MERCAN_API void mercan_model_free(mercan_model * model);
MERCAN_API const char * mercan_model_architecture(const mercan_model * model);
MERCAN_API const char * mercan_model_tokenizer(const mercan_model * model);
// True only for a NedoLM model with the exact CHAT32 control-token vocabulary.
MERCAN_API bool mercan_model_uses_chat32(const mercan_model * model);

MERCAN_API mercan_context * mercan_context_create(mercan_model * model, mercan_context_params params);
MERCAN_API void mercan_context_free(mercan_context * ctx);

// Reset all logical sequence/KV state while keeping model/context allocations alive.
// clear_data=true also zeroes backend cache buffers where supported.
MERCAN_API int32_t mercan_context_reset(mercan_context * ctx, bool clear_data);

// Keep the first token_count decoded positions and discard later KV state.
// Returns 0 on success. Backends that cannot partially rewind return an error.
MERCAN_API int32_t mercan_context_rewind(mercan_context * ctx, uint32_t token_count);

// Returns token count on success. If capacity is too small, returns -required_count.
MERCAN_API int32_t mercan_tokenize(
    mercan_model * model,
    const char * text,
    size_t text_len,
    bool add_special,
    bool parse_special,
    mercan_token * out_tokens,
    int32_t capacity);

// Decodes a contiguous token batch. Position tracking is maintained by the context.
MERCAN_API int32_t mercan_decode(mercan_context * ctx, const mercan_token * tokens, int32_t n_tokens);

// Samples one token from the latest logits using a backend-independent policy.
// The RNG state lives on the context and survives calls until reset.
MERCAN_API mercan_token mercan_sample_next(mercan_context * ctx, mercan_sampler_params params);
// Like sample_next, but excludes the specified IDs before greedy/top-k/top-p sampling.
MERCAN_API mercan_token mercan_sample_next_masked(mercan_context * ctx, mercan_sampler_params params,
    const mercan_token * banned_tokens, int32_t banned_count);

MERCAN_API const float * mercan_logits(mercan_context * ctx);
MERCAN_API int32_t mercan_vocab_size(mercan_model * model);
MERCAN_API uint32_t mercan_context_size(mercan_context * ctx);
MERCAN_API mercan_token mercan_bos_token(mercan_model * model);
MERCAN_API mercan_token mercan_eos_token(mercan_model * model);
MERCAN_API mercan_token mercan_pad_token(mercan_model * model);

// True when the model's vocabulary marks `token` as end-of-generation
// (EOS, EOT, <|im_end|>-style turn terminators, ...). Prefer this over
// hard-coded token IDs, which differ between architectures.
MERCAN_API bool mercan_token_is_eog(mercan_model * model, mercan_token token);

// Returns bytes written, or negative required capacity.
MERCAN_API int32_t mercan_token_to_piece(
    mercan_model * model,
    mercan_token token,
    char * out,
    int32_t capacity,
    bool special);

/* Gulec K1 T-Free encoder (run 1717933). Separate from autoregressive decode.
 * IDs are native tokenizer IDs: roots 0..31999, morphs 0..336 (unshifted).
 * Each offsets array contains units+1 entries, starts at zero and ends at
 * the corresponding ID count. Exactly one document per call, no KV cache.
 * Output is row-major [units,512], contextual vectors, not pooled/normalized
 * sentence embeddings. Model is immutable and calls may run concurrently.
 */
typedef struct mercan_gulec_model mercan_gulec_model;
#define MERCAN_GULEC_DIM 512u
#define MERCAN_GULEC_MAX_UNITS 2048u
MERCAN_API mercan_gulec_model * mercan_gulec_load(const char * path);
MERCAN_API void mercan_gulec_free(mercan_gulec_model * model);
MERCAN_API const char * mercan_gulec_last_error(void);
MERCAN_API int32_t mercan_gulec_encode(
    const mercan_gulec_model * model,
    const int32_t * roots, size_t root_count, const uint32_t * root_offsets,
    const int32_t * morphs, size_t morph_count, const uint32_t * morph_offsets,
    uint32_t units, float * output, size_t output_count);


/* Experimental Gulec vMTP FP32 CPU decoder; separate from LFM3 and encoder.
 * Input/output units use native lexical IDs [0,31999], morph IDs [0,336].
 * The caller must use the exact V4 tokenizer and realize/fallback predicted
 * programs before committing them as the next input. No EOS is supervised.
 * Model weights are mmap read-only; contexts own KV, position and RNG.
 * Calls on a single context must be serialized. Context retains model.
 */
typedef struct mercan_gulec_vmtp_model mercan_gulec_vmtp_model;
typedef struct mercan_gulec_vmtp_context mercan_gulec_vmtp_context;
#define MERCAN_GULEC_VMTP_DIM 896u
#define MERCAN_GULEC_VMTP_MAX_SLOTS 64u
typedef struct mercan_gulec_vmtp_unit {
    uint32_t root_count, morph_count;
    int32_t roots[64], morphs[64];
} mercan_gulec_vmtp_unit;
MERCAN_API const char * mercan_gulec_vmtp_last_error(void);
MERCAN_API mercan_gulec_vmtp_model * mercan_gulec_vmtp_load(const char * path);
MERCAN_API void mercan_gulec_vmtp_free(mercan_gulec_vmtp_model * model);
MERCAN_API mercan_gulec_vmtp_context * mercan_gulec_vmtp_context_create(
    const mercan_gulec_vmtp_model * model, uint32_t capacity, uint64_t seed);
MERCAN_API void mercan_gulec_vmtp_context_free(mercan_gulec_vmtp_context * ctx);
MERCAN_API int32_t mercan_gulec_vmtp_reset(mercan_gulec_vmtp_context * ctx, uint64_t seed);
MERCAN_API uint32_t mercan_gulec_vmtp_position(const mercan_gulec_vmtp_context * ctx);
MERCAN_API int32_t mercan_gulec_vmtp_decode_unit(
    mercan_gulec_vmtp_context * ctx, const mercan_gulec_vmtp_unit * unit);
MERCAN_API int32_t mercan_gulec_vmtp_predict(
    mercan_gulec_vmtp_context * ctx, float temperature, uint32_t top_k,
    mercan_gulec_vmtp_unit * predicted);
MERCAN_API int32_t mercan_gulec_vmtp_hidden(
    const mercan_gulec_vmtp_context * ctx, float * output, size_t count);

/* Structured program API: one context position may contain multiple IDs.
 * The serialized program is provider-owned. A native program backend and its
 * tokenizer are registered through the append-only SDK v1 descriptors.
 * No executable code is loaded from model files. Contexts are serialized.
 */
#define MERCAN_PROGRAM_MAX_IDS 128u
typedef struct mercan_program_v1 {
    uint32_t count;
    mercan_token ids[MERCAN_PROGRAM_MAX_IDS];
} mercan_program_v1;
typedef struct mercan_program_session mercan_program_session;
MERCAN_API const char * mercan_program_last_error(void);
/* 1: registered structured architecture; 0: ordinary/unknown; -1: invalid file */
MERCAN_API int32_t mercan_program_probe(const char * path);
/* NULL/empty override: require exactly the model-declared tokenizer.
 * An explicit alternative must be a registered preview provider whose
 * validation accepts the model contract. Preview is never automatic.
 */
MERCAN_API mercan_program_session * mercan_program_open(
    const char * path, uint32_t capacity, uint64_t seed, const char * preview_tokenizer);
MERCAN_API void mercan_program_free(mercan_program_session * session);
MERCAN_API int32_t mercan_program_count(
    mercan_program_session * session, const char * text, size_t length);
MERCAN_API int32_t mercan_program_prefill(
    mercan_program_session * session, const char * text, size_t length, uint64_t seed);
/* One full predicted, realized and committed program. Returns byte count,
 * 0 at context limit or model-declared EOS, or -1 on error. EOS is sticky
 * until reset/prefill and is not committed to the context. The caller buffers partial UTF-8.
 * Use a 16 KiB output buffer; never split a program into ordinary tokens.
 */
MERCAN_API int32_t mercan_program_next(
    mercan_program_session * session, float temperature, uint32_t top_k,
    char * output, int32_t capacity);
MERCAN_API int32_t mercan_program_reset(mercan_program_session * session, uint64_t seed);
MERCAN_API uint32_t mercan_program_position(const mercan_program_session * session);

#ifdef __cplusplus
}
#endif

#endif
